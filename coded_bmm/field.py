"""素数模域 GF(p) 上的基础运算。

只依赖 NumPy，全部在 CPU 上运行。所有数组使用 int64 存储域元素，
乘法按 1024 分块，保证任何单次整数乘积之和不超出 int64 范围
（p 不超过约 20 亿时，1024 次 (p-1)^2 累加仍安全）。
"""

from __future__ import annotations

import numpy as np

# int64 下安全的单次归约长度：(CHUNK - 1) * (p-1)^2 + (p-1) < 2**63
_DOT_CHUNK = 1024
_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


class InconsistentSystem(ValueError):
    """模域线性方程组无解（证据与容错合同不符）。"""


def is_prime(n: int) -> bool:
    """对 64 位以内整数确定性的 Miller-Rabin 素性判定。"""
    if n < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % small == 0:
            return n == small
    d = n - 1
    s = 0
    while d % 2 == 0:
        s += 1
        d //= 2
    for a in _MR_BASES:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


class Field:
    """素数模域及常用向量化运算。"""

    def __init__(self, modulus: int):
        if not isinstance(modulus, int) or not is_prime(modulus):
            raise ValueError(f"modulus 必须是素数，收到 {modulus!r}")
        self.p = modulus

    # ---------------------------------------------------------------- 基本量
    @staticmethod
    def is_prime(n: int) -> bool:
        """对 64 位以内整数确定性的 Miller-Rabin 素性判定。"""
        return is_prime(n)
    def __eq__(self, other: object) -> bool:
        return isinstance(other, Field) and other.p == self.p

    def __hash__(self) -> int:
        return hash(("Field", self.p))

    def reduce(self, values: np.ndarray) -> np.ndarray:
        """任意整数数组归约到 [0, p) 的域元素，返回 int64。"""
        values = np.asarray(values)
        if values.size == 0:
            return values.astype(np.int64, copy=False).reshape(values.shape)
        return np.mod(values, self.p).astype(np.int64)

    def inv(self, x: int) -> int:
        """单个域元素求逆，零元素拒绝。"""
        x %= self.p
        if x == 0:
            raise ZeroDivisionError("域零没有乘法逆")
        return pow(x, self.p - 2, self.p)

    def batch_inv(self, x: np.ndarray) -> np.ndarray:
        """Montgomery 批量求逆，一次扩展欧几里得换一组逆元。"""
        x = self.reduce(np.asarray(x, dtype=np.int64))
        n = x.size
        out = np.empty(n, dtype=np.int64)
        prefix = np.ones(n, dtype=np.int64)
        running = 1
        for i in range(n):
            if x[i] == 0:
                raise ZeroDivisionError("批量求逆不能包含域零")
            running = running * int(x[i]) % self.p
            prefix[i] = running
        acc = self.inv(running)
        for i in range(n - 1, -1, -1):
            prev = int(prefix[i - 1]) if i else 1
            out[i] = acc * prev % self.p
            acc = acc * int(x[i]) % self.p
        return out

    # ---------------------------------------------------------------- 线性代数
    def solve(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """解方阵（或长方阵）模域线性系统 ``A x = B``。

        ``b`` 可以是一维或二维（列数任意，按批同时消元）。行数少于
        变量数、或系统不一致时抛出 :class:`InconsistentSystem`。
        """
        p = self.p
        mat = self.reduce(np.asarray(a, dtype=np.int64)).astype(np.int64).copy()
        rhs = self.reduce(np.asarray(b, dtype=np.int64))
        one = rhs.ndim == 1
        if one:
            rhs = rhs.reshape(-1, 1)
        else:
            rhs = rhs.astype(np.int64, copy=True)
        m, n_var = mat.shape
        if rhs.shape[0] != m or m < n_var:
            raise InconsistentSystem("方程组行不足或右端形状不匹配")
        n_rhs = rhs.shape[1]
        row = 0
        for col in range(n_var):
            pivot = -1
            for cand in range(row, m):
                if mat[cand, col] != 0:
                    pivot = cand
                    break
            if pivot < 0:
                raise InconsistentSystem(f"第 {col} 列找不到主元")
            if pivot != row:
                mat[[row, pivot]] = mat[[pivot, row]]
                rhs[[row, pivot]] = rhs[[pivot, row]]
            inv_p = self.inv(int(mat[row, col]))
            # 主元行归一化（只扫剩余列，逐元素乘积不会溢出）
            mat[row, col:] = (mat[row, col:].astype(object) * inv_p % p).astype(np.int64)
            rhs[row] = (rhs[row].astype(object) * inv_p % p).astype(np.int64)
            for r in range(m):
                if r == row or mat[r, col] == 0:
                    continue
                factor = int(mat[r, col])
                mat[r, col:] = (mat[r, col:] - factor * mat[row, col:]) % p
                rhs[r] = (rhs[r] - factor * rhs[row]) % p
            row += 1
        # 消元后零行对应的右端必须为零，否则系统不一致
        for r in range(row, m):
            if np.any(rhs[r] != 0):
                raise InconsistentSystem("消元后存在矛盾行")
        x = rhs[:n_var]
        return x[:, 0] if one else x

    def mat_mul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """模域矩阵乘，分块归约防止 int64 溢出。"""
        p = self.p
        a = self.reduce(a)
        b = self.reduce(b)
        if a.shape[1] != b.shape[0]:
            raise ValueError(f"矩阵形状不匹配：{a.shape} @ {b.shape}")
        m, k = a.shape
        n = b.shape[1]
        out = np.zeros((m, n), dtype=np.int64)
        for start in range(0, k, _DOT_CHUNK):
            end = min(start + _DOT_CHUNK, k)
            block = np.matmul(a[:, start:end], b[start:end, :])
            out = (out + block) % p
        return out

    # ---------------------------------------------------------------- 多项式
    def eval_poly(self, coeffs: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Horner 求值。

        ``coeffs`` 形状 (d, ...)，第 0 轴是从常数项到最高次的系数；
        返回 ``len(points)`` 行、其余轴与系数一致的取值数组。
        """
        p = self.p
        coeffs = self.reduce(np.asarray(coeffs, dtype=np.int64))
        pts = self.reduce(np.asarray(points, dtype=np.int64))
        if coeffs.shape[0] == 0:
            raise ValueError("零次多项式也至少需要一个系数")
        result = np.zeros((pts.size,) + coeffs.shape[1:], dtype=np.int64)
        for c in coeffs[::-1]:
            result = (result * pts.reshape((-1,) + (1,) * c.ndim) + c) % p
        return result

    def lagrange_coeffs(self, points: np.ndarray) -> np.ndarray:
        """返回插值矩阵 L：``coeffs = L @ values``（全部在同一域点集上）。"""
        p = self.p
        pts = self.reduce(np.asarray(points, dtype=np.int64))
        n = pts.size
        if np.unique(pts).size != n:
            raise ValueError("插值域点必须互异")
        # 预计算每个点的基多项式分母 prod_{j != i}(x_i - x_j)
        diff = pts.reshape(-1, 1) - pts.reshape(1, -1)
        np.fill_diagonal(diff, 1)
        denom = np.ones(n, dtype=np.int64)
        for j in range(n):
            denom = denom * diff[:, j] % p
        denom_inv = self.batch_inv(denom)
        basis = np.zeros((n, n), dtype=np.int64)
        for i in range(n):
            poly = np.zeros(n, dtype=np.int64)
            poly[0] = 1
            degree = 0
            for j in range(n):
                if j == i:
                    continue
                # 乘一次 (x - x_j)
                shifted = np.zeros(n, dtype=np.int64)
                shifted[1:degree + 2] = poly[:degree + 1]
                poly = (shifted - int(pts[j]) * poly) % p
                degree += 1
            basis[i] = poly * int(denom_inv[i]) % p
        # basis[i] 是 L_i(x) 系数；L 的第 k 行是各基多项式 x^k 系数
        return basis.T.copy()

    def poly_divmod(self, q: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """域上多项式带余除法，返回 (商, 余)，系数按常数项升序。"""
        p = self.p
        q = self.reduce(np.asarray(q, dtype=np.int64))
        g = self.reduce(np.asarray(g, dtype=np.int64))
        if g.size == 0 or np.all(g == 0):
            raise ZeroDivisionError("除式不能是零多项式")
        deg_g = int(np.nonzero(g)[0].max())
        if deg_g == 0:
            return q * self.inv(int(g[0])) % p, np.zeros(0, dtype=np.int64)
        deg_q = int(np.nonzero(q)[0].max()) if np.any(q) else -1
        rem = q.copy()
        quot = np.zeros(max(q.size - deg_g, 0), dtype=np.int64)
        inv_lead = self.inv(int(g[deg_g]))
        while deg_q >= deg_g:
            shift = deg_q - deg_g
            c = int(rem[deg_q]) * inv_lead % p
            if shift >= quot.size:
                grown = np.zeros(shift + 1, dtype=np.int64)
                grown[:quot.size] = quot
                quot = grown
            quot[shift] = c
            rem[shift:shift + deg_g + 1] = (
                rem[shift:shift + deg_g + 1] - c * g[:deg_g + 1]
            ) % p
            rem[deg_q] = 0
            nonzero = np.nonzero(rem)[0]
            deg_q = int(nonzero.max()) if nonzero.size else -1
        if deg_q < 0:
            rem = np.zeros(0, dtype=np.int64)
        return quot, rem

    def poly_from_roots(self, roots: np.ndarray) -> np.ndarray:
        """构造 ∏(x - root)，系数按常数项升序。"""
        p = self.p
        poly = np.ones(1, dtype=np.int64)
        for root in self.reduce(np.asarray(roots, dtype=np.int64)):
            grown = np.zeros(poly.size + 1, dtype=np.int64)
            grown[1:] = poly
            poly = (grown - int(root) * np.pad(poly, (0, 1))) % p
        return poly
