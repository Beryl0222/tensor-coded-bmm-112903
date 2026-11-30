"""Berlekamp-Welch 删除+错误解码（逐输出元素独立解码）。

每个输出位置 (row, col) 上，工作端的编码结果是次数小于 r 的多项式 f(x)
在各域点的取值，因此每个元素是一条独立的 Reed-Solomon 码字。已知删除点
（永久不可用、权重引用不符、重复矛盾中被搁置的一方）先从样本中剔除，剩余
u 个好点上构造经典 BW 系统

    Q0(x_i) = y_i E0(x_i),   Q0 = f * E0,  deg Q0 < r + e,
    E0 为首一 e 次多项式

删除定位多项式 Gamma 在好点上非零，原方程两边约去 Gamma(x_i) 后即得上式。
可解条件 ``u >= r + 2e``，等价于整批条件 ``n >= r + s + 2e``。

实现分两阶段：先一次性向量化做 e=0 删除插值并复核，只对真正矛盾的元素
逐元素跑 BW，无错误场景的开销与单次插值相当。超出错误名额的矛盾直接报告
涉及的工作端与行块。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from coded_bmm.field import Field, InconsistentSystem

_DOT_CHUNK = 1024


class DecodeConflict(RuntimeError):
    """可排除的矛盾过多，没有与容错合同相符的原始结果。"""

    def __init__(self, message: str, *, mismatched_workers: frozenset[str],
                 row_offsets: tuple[int, ...]):
        super().__init__(message)
        self.mismatched_workers = mismatched_workers
        self.row_offsets = tuple(sorted(set(row_offsets)))


@dataclass(frozen=True)
class DecodedRows:
    """一个行跨度的解码产物（系数按 part_index 排列，仍是域元素）。"""

    coeffs: np.ndarray            # r x rows x cols，域元素
    corrected_workers: frozenset[str]
    unknown_errors: int
    erasures: tuple[str, ...]
    mode: str                     # "erasure-interpolation" | "error-corrected"
    row_offset: int


def _chunked_mod_matmul(fld: Field, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """二维模域矩阵乘，分块归约防止 int64 溢出。"""
    k = a.shape[1]
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.int64)
    for start in range(0, k, _DOT_CHUNK):
        end = min(start + _DOT_CHUNK, k)
        out = (out + np.matmul(a[:, start:end], b[start:end, :])) % fld.p
    return out


def decode_rows(fld: Field, worker_names: list[str], points: np.ndarray,
                values: np.ndarray, erasures: set[str], r: int,
                max_errors: int, row_offset: int,
                erasure_values: dict[str, np.ndarray] | None = None) -> DecodedRows:
    """对一个行跨度逐元素解码。

    参数
    ----
    worker_names, points, values:
        全部已登记工作端的名字、域点、取值（删除位置给占位零）。
    erasures:
        已知删除工作端集合（缺失、权重身份不符、重复矛盾中被搁置的一方）。
    values: 形状 n x rows x cols。
    erasure_values:
        可选的矛盾搁置原值（按工作端名），仅用于复核报告，不参与求解。
    """
    points = fld.reduce(np.asarray(points, dtype=np.int64))
    values = fld.reduce(np.asarray(values, dtype=np.int64))
    n = points.size
    rows, n_cols = values.shape[1], values.shape[2]
    if values.ndim != 3 or values.shape[0] != n:
        raise ValueError("values 形状应为 (工端数, 行数, 列数)")
    if len(worker_names) != n or len(set(worker_names)) != n:
        raise ValueError("worker_names 与 points 长度不一致或名字重复")
    good_idx = np.array([i for i, w in enumerate(worker_names)
                         if w not in erasures], dtype=np.int64)
    erasure_idx = np.array([i for i, w in enumerate(worker_names)
                            if w in erasures], dtype=np.int64)
    u = good_idx.size
    if u < r:
        raise DecodeConflict(
            f"可用分片 {u} 个少于行块数 {r}，区域不可恢复",
            mismatched_workers=frozenset(erasures),
            row_offsets=(row_offset,),
        )

    good_x = points[good_idx]
    good_y = values[good_idx]                            # u x rows x cols
    max_e = min(max_errors, (u - r) // 2)
    names = worker_names

    # ---- 第一阶段：向量化 e=0 删除插值，只对矛盾元素升级 BW --------------
    # 删除点已从 good_* 中剔除；Gamma 在好点上非零可约去，BW 直接在好点上解
    interp = fld.lagrange_coeffs(good_x)[:r]             # r x u（截去高次）
    # 一次模域矩阵乘得到全部元素的 r 个低次系数
    flat_y = good_y.reshape(u, rows * n_cols)
    coeffs = _chunked_mod_matmul(fld, interp, flat_y).reshape(
        r, rows, n_cols,
    )
    # 用全部好点复核低次多项式，定位真正含错的 (row, col)
    fitted_good = fld.eval_poly(coeffs, good_x)         # u x rows x cols
    mismatch = np.any(fitted_good != good_y, axis=0)   # rows x cols
    bad_positions = np.argwhere(mismatch)

    corrected_workers: set[str] = set()
    total_unknown = 0
    saw_error = bad_positions.shape[0] > 0

    if saw_error and max_e < 1:
        bad_workers = {
            names[int(good_idx[k])]
            for k in np.nonzero(
                np.any(fitted_good != good_y, axis=(1, 2)),
            )[0]
        }
        raise DecodeConflict(
            f"出现矛盾点但错误名额为 0；涉及工作端 {sorted(bad_workers)}",
            mismatched_workers=frozenset(bad_workers),
            row_offsets=(row_offset,),
        )

    # ---- 第二阶段：仅对含错元素逐元素跑 Berlekamp-Welch -----------------
    for row, col in bad_positions:
        y = good_y[:, row, col]
        check = fitted_good[:, row, col]
        bad = np.nonzero(check != y)[0]
        e0_bad_workers = frozenset(
            names[int(good_idx[k])] for k in bad
        )
        try:
            f_cols, bad_workers = _decode_element(
                fld, names, good_idx, good_x, y,
                r, max_e, row_offset, int(row), int(col),
            )
        except DecodeConflict as exc:
            # 超名额导致 BW 失败时，至少带回 e=0 检测出的矛盾工作端
            raise DecodeConflict(
                str(exc),
                mismatched_workers=exc.mismatched_workers or e0_bad_workers,
                row_offsets=exc.row_offsets,
            ) from None
        coeffs[:, row, col] = f_cols
        corrected_workers |= bad_workers
        total_unknown += 1

    # 整体复核只在非删除点上进行；被纠正工作端上的矛盾是错误本身，
    # 只要矛盾工作端集合在错误名额内即视为成功
    fitted = fld.eval_poly(coeffs, points)
    mismatch_mask = np.any(fitted[good_idx] != values[good_idx], axis=(1, 2))
    mismatch_workers = {
        names[int(good_idx[k])] for k in np.nonzero(mismatch_mask)[0]
    }
    unexpected = mismatch_workers - corrected_workers
    if unexpected or len(mismatch_workers) > max_errors:
        raise DecodeConflict(
            f"工作端 {sorted(mismatch_workers)} 的矛盾无法在错误名额 "
            f"{max_errors} 内排除（意外矛盾：{sorted(unexpected)}）",
            mismatched_workers=frozenset(mismatch_workers),
            row_offsets=(row_offset,),
        )
    corrected_workers |= mismatch_workers
    corrected_workers |= _erasure_value_conflicts(
        names, erasure_idx, fitted, erasure_values,
    )
    return DecodedRows(
        coeffs=coeffs,
        corrected_workers=frozenset(corrected_workers),
        unknown_errors=total_unknown,
        erasures=tuple(names[int(i)] for i in erasure_idx),
        mode="error-corrected" if saw_error else "erasure-interpolation",
        row_offset=row_offset,
    )


def _decode_element(fld: Field, names: list[str], good_idx: np.ndarray,
                    good_x: np.ndarray, y: np.ndarray,
                    r: int, max_e: int, row_offset: int, row: int, col: int
                    ) -> tuple[np.ndarray, set[str]]:
    """单个输出元素的 BW 求解，返回 (f 的 r 个系数, 矛盾工作端集合)。

    删除点已在调用前剔除，这里只处理 u 个好点上的未知错误。
    """
    u = good_x.size
    last: DecodeConflict | None = None
    for e in range(1, max_e + 1):
        if u < r + 2 * e:
            break
        mat, rhs = _build_equations(fld, good_x, r, e, y)
        n_var = mat.shape[1]
        try:
            sol = fld.solve(mat[:n_var], rhs[:n_var])
        except InconsistentSystem as exc:
            last = DecodeConflict(
                f"元素({row},{col}) e={e} 档 BW 系统无解：{exc}",
                mismatched_workers=frozenset(),
                row_offsets=(row_offset,),
            )
            continue
        n_q = r + e
        q0 = sol[:n_q]
        e0 = np.concatenate([sol[n_q:], np.ones(1, dtype=np.int64)])
        f_coeffs, rem = fld.poly_divmod(
            q0, e0[: int(np.nonzero(e0)[0].max()) + 1],
        )
        if rem.size and np.any(rem != 0):
            last = DecodeConflict(
                f"元素({row},{col}) Q0 不能被错误定位多项式整除",
                mismatched_workers=frozenset(),
                row_offsets=(row_offset,),
            )
            continue
        f_coeffs = np.pad(f_coeffs, (0, r - f_coeffs.size))
        check = fld.eval_poly(f_coeffs, good_x)
        bad = np.nonzero(check != y)[0]
        if bad.size <= e:
            workers = {names[int(good_idx[int(i)])] for i in bad}
            return f_coeffs, workers
        last = DecodeConflict(
            f"元素({row},{col}) 仍有 {bad.size} 个矛盾点，超过名额 {e}",
            mismatched_workers=frozenset(
                names[int(good_idx[int(i)])] for i in bad
            ),
            row_offsets=(row_offset,),
        )
    raise last or DecodeConflict(
        f"元素({row},{col}) 证据不足以在名额 {max_e} 内恢复",
        mismatched_workers=frozenset(),
        row_offsets=(row_offset,),
    )


def _erasure_value_conflicts(names: list[str], erasure_idx: np.ndarray,
                             fitted: np.ndarray,
                             erasure_values: dict[str, np.ndarray] | None
                             ) -> set[str]:
    """搁置的矛盾回收值与恢复结果不符时登记（不占未知错误名额）。"""
    if not erasure_values:
        return set()
    out: set[str] = set()
    for i in erasure_idx:
        name = names[int(i)]
        if name in erasure_values and not np.array_equal(
            fitted[i], erasure_values[name]
        ):
            out.add(name)
    return out


def _build_equations(fld: Field, good_points: np.ndarray,
                     r: int, e: int,
                     y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """非删除点上的经典 Berlekamp-Welch 系统。

    删除定位多项式 Gamma 在好点上非零，方程
    ``Q(x_i) = y_i Gamma(x_i) E0(x_i)`` 两边约去 Gamma(x_i) 后变为

        Q0(x_i) = y_i E0(x_i),   Q0 = f * E0,  deg Q0 < r + e

    其中 E0 是次数恰为 e 的首一多项式（e 个自由系数）。变量总数
    (r+e) + e = r+2e，与可解条件 u >= r+2e 对齐。返回 (M, rhs)，
    E0 首一项 x^e 的贡献放在右端。
    """
    p = fld.p
    u = good_points.size
    xs = good_points
    # E0 = e0_0 + ... + e0_{e-1} x^{e-1} + x^e
    e_powers = np.ones((u, e), dtype=np.int64)
    for k in range(1, e):
        e_powers[:, k] = e_powers[:, k - 1] * xs % p
    n_q = r + e
    q_cols = np.zeros((u, n_q), dtype=np.int64)
    x_pow = np.ones(u, dtype=np.int64)
    for k in range(n_q):
        q_cols[:, k] = x_pow
        x_pow = x_pow * xs % p
    e_cols = (-y[:, None] * e_powers) % p
    mat = np.concatenate([q_cols, e_cols], axis=1) % p
    x_e = np.ones(u, dtype=np.int64)
    for _ in range(e):
        x_e = x_e * xs % p
    rhs = y * x_e % p
    return mat, rhs
