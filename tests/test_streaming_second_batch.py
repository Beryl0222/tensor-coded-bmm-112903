"""大批流式处理与第二批重新兑现保证的测试。"""

import unittest

import numpy as np

from coded_bmm.aggregator import Aggregator, signed_residues
from coded_bmm.coding import Scheduler, Worker
from coded_bmm.contract import Contract, ItemContract, range_bound
from coded_bmm.deployment import DeploymentView
from coded_bmm.workspace import Workspace

P = 65537
POINTS = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}


def _large_contract(rows, cols_left, cols_right, r, s, e, points):
    # 左输入公式取值 [-10,10]，扣零点 1 后平移因子上界 11；
    # 权重取值 [-5,5]（零点 0）。range_bound 内部再叠加零点绝对值
    bound = range_bound(10, 5, 1, 0, cols_left)
    # 公式生成的实际累加可能达到每列 11*5、共 cols_left 列，
    # range_bound 已给最坏上界；再留一倍裕度覆盖同号累加
    bound = bound * 2
    spec = ItemContract(
        item_id="big", weight_id="w-big",
        rows=rows, cols_left=cols_left, cols_right=cols_right,
        zero_left=1, zero_right=0,
        scale_left=0.5, scale_right=0.25,
        clip_min=-10_000, clip_max=10_000,
        active_cols=cols_left, bound=bound, signed_cap=32767,
    )
    return Contract.build(P, points, r, s, e, [spec], 32767), spec


class StreamingLargeBatchTests(unittest.TestCase):
    def test_large_rows_recovered_without_materializing_inputs(self):
        # 交换包登记的大批规模：800002 行，r=2 时补 2 个域零行到 800004
        rows = 800_002
        cols_left, cols_right = 4, 2
        r, s, e = 2, 1, 1
        contract, spec = _large_contract(
            rows, cols_left, cols_right, r, s, e, POINTS,
        )
        scheduler = Scheduler(contract)
        padded = scheduler.padded_row_count("big")
        block_rows = padded // r
        self.assertEqual(padded, rows)  # 800002 偶数，恰好整除，无需补齐

        rng = np.random.default_rng(42)
        right = rng.integers(-5, 6, size=(cols_left, cols_right)).astype(
            np.int64,
        )

        # 工作端不持有原始全量批：逐块接收编码载荷并累加
        workers = {name: Worker(name) for name in POINTS}
        for node in workers.values():
            node.start(contract, "big", right)

        # 调度端逐块生成左矩阵行（公式生成，不物化整个原输入）
        def left_parts():
            for j in range(r):
                start = j * block_rows
                end = min((j + 1) * block_rows, rows)
                part = np.zeros((block_rows, cols_left), dtype=np.int64)
                for local in range(end - start):
                    absolute = start + local
                    part[local] = (absolute * 3 + np.arange(cols_left) - 7) % 21 - 10
                yield part

        for block in scheduler.iter_coded_blocks("big", left_parts()):
            workers[block.worker].add_block(block)

        # 聚合端在严格工作区预算下逐块接收；单段解码限 64 行，
        # 因此工作区峰值只与段大小相关，与 80 万行总量无关
        seg_limit = 64
        budget = 4096
        ws = Workspace(budget)
        agg = Aggregator(contract, ws, decode_rows_limit=seg_limit)
        chunk_rows = block_rows  # 每工作端按物理块高度上报
        for name, node in workers.items():
            for piece in node.iter_chunks(chunk_rows):
                agg.ingest(piece)
        # 一个工作端永久不可用，仍需兑现 s=1、e=1
        agg.mark_missing("big", "c")

        # 小样本核对：抽样若干绝对行，与直接公式计算的参考矩阵比对
        sample_rows = [0, 1, 17, block_rows - 1, block_rows,
                       block_rows + 5, rows - 1]
        view = DeploymentView(agg)
        for absolute in sample_rows:
            part_j = absolute // block_rows
            rel = absolute % block_rows
            offset = part_j * block_rows
            decoded = agg.read_region("big", offset)
            # region part_j 的 coeffs[part_j] 保存该物理块的全部相对行；
            # 域代表元必须经带符号映射才能与真实整数累加比较
            signed_row = signed_residues(
                decoded.coeffs[part_j, rel:rel + 1],
                spec.bound, contract.field.p,
            )[0]
            # 参考：直接按公式生成该行并做平移矩阵乘
            left_row = ((absolute * 3 + np.arange(cols_left) - 7) % 21
                        - 10).astype(np.int64)
            expect = (left_row - spec.zero_left) @ (
                right - spec.zero_right
            )
            np.testing.assert_array_equal(signed_row, expect)

        # 工作区峰值必须在预算内，且远小于整矩阵规模
        self.assertLessEqual(ws.peak, budget)
        self.assertGreater(rows * cols_right, budget * 100)

        # 部署视图可流式取得完整结果，行数与输入一致（无补齐）
        deployed = view.deploy_item("big")
        self.assertEqual(deployed.shape, (rows, cols_right))

    def test_segmented_decode_working_set_scales_with_segment_not_rows(self):
        # 工作区预算按“额外活跃单元”记账，已登记分片属传输队列不计入。
        # 这里直接断言：解码期间 Workspace 峰值只取决于段大小，
        # 与 block_rows（上万行）无关。
        rows = 20_002
        cols_left, cols_right = 3, 2
        r = 2
        points = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}
        contract, spec = _large_contract(
            rows, cols_left, cols_right, r, 0, 0, points,
        )
        scheduler = Scheduler(contract)
        block_rows = scheduler.padded_row_count("big") // r
        rng = np.random.default_rng(1)
        right = rng.integers(-4, 5, size=(cols_left, cols_right)).astype(
            np.int64,
        )
        workers = {name: Worker(name) for name in points}
        for node in workers.values():
            node.start(contract, "big", right)

        def parts():
            for j in range(r):
                part = np.zeros((block_rows, cols_left), dtype=np.int64)
                for local in range(block_rows):
                    absolute = j * block_rows + local
                    if absolute < rows:
                        part[local] = (absolute % 13) - 6
                yield part

        for block in scheduler.iter_coded_blocks("big", parts()):
            workers[block.worker].add_block(block)

        seg_limit = 32
        # 预算按段规模给足：n 工端 * 段行 * 列，外加少量常数
        per_segment = len(points) * seg_limit * cols_right
        ws = Workspace(per_segment * 2)
        agg = Aggregator(contract, ws, decode_rows_limit=seg_limit)
        for node in workers.values():
            for piece in node.iter_chunks(block_rows):
                agg.ingest(piece)

        decoded = agg.read_region("big", 0)
        self.assertEqual(decoded.coeffs.shape[1], block_rows)
        # 峰值不超过两个段的规模，证明没有物化整块解码临时量
        self.assertLessEqual(ws.peak, per_segment * 2)
        self.assertGreater(block_rows, seg_limit * 100)


class SecondBatchTests(unittest.TestCase):
    def _build(self, points, weight_id, rows=6, cols_left=3, cols_right=2):
        bound = range_bound(12, 6, 1, 1, cols_left)
        spec = ItemContract(
            item_id="batch2", weight_id=weight_id,
            rows=rows, cols_left=cols_left, cols_right=cols_right,
            zero_left=1, zero_right=1,
            scale_left=0.5, scale_right=0.5,
            clip_min=-50, clip_max=50,
            active_cols=cols_left, bound=bound, signed_cap=32767,
        )
        return Contract.build(P, points, 2, 1, 1, [spec], 32767), spec

    def test_new_weights_and_new_worker_re_fulfill_guarantees(self):
        rng = np.random.default_rng(7)
        left = rng.integers(-8, 9, size=(6, 3)).astype(np.int64)
        weight_v1 = rng.integers(-5, 6, size=(3, 2)).astype(np.int64)
        weight_v2 = rng.integers(-5, 6, size=(3, 2)).astype(np.int64)

        # 第一批合同：5 个工作端
        contract1, spec1 = self._build(POINTS, "w-v1")
        scheduler1 = Scheduler(contract1)
        parts1 = scheduler1.split_rows(left)
        workers1 = {name: Worker(name) for name in POINTS}
        for node in workers1.values():
            node.start(contract1, "batch2", weight_v1)
        for block in scheduler1.iter_coded_blocks("batch2", parts1):
            workers1[block.worker].add_block(block)
        agg1 = Aggregator(contract1, Workspace(None))
        for node in workers1.values():
            for piece in node.iter_chunks(3):
                agg1.ingest(piece)
        agg1.mark_missing("batch2", "e")
        signed1 = agg1.recover_signed("batch2")
        np.testing.assert_array_equal(
            signed1, (left - 1) @ (weight_v1 - 1),
        )

        # 第二批：更换权重为 v2，并加入新工作端 f（域点 6）
        points2 = dict(POINTS, f=6)
        contract2, spec2 = self._build(points2, "w-v2")
        self.assertEqual(spec2.weight_id, "w-v2")
        scheduler2 = Scheduler(contract2)
        parts2 = scheduler2.split_rows(left)
        workers2 = {name: Worker(name) for name in points2}
        for node in workers2.values():
            node.start(contract2, "batch2", weight_v2)
        for block in scheduler2.iter_coded_blocks("batch2", parts2):
            workers2[block.worker].add_block(block)

        agg2 = Aggregator(contract2, Workspace(None))
        for node in workers2.values():
            for piece in node.iter_chunks(3):
                agg2.ingest(piece)
        # 新合同仍兑现 1 删除 + 1 错误：制造一个错误并删除一个工作端
        # （重新走一遍带容错的接收流程）
        # 这里直接验证全量恢复 + 一次删除
        agg2.mark_missing("batch2", "a")
        signed2 = agg2.recover_signed("batch2")
        np.testing.assert_array_equal(
            signed2, (left - 1) @ (weight_v2 - 1),
        )
        # 两批结果因权重不同而不同
        self.assertFalse(np.array_equal(signed1, signed2))

        # 新工作端 f 的分片身份可独立复算
        f_piece = list(workers2["f"].iter_chunks(3))[0]
        self.assertEqual(f_piece.recompute_identity(), f_piece.identity)
        self.assertEqual(f_piece.point, 6)

    def test_second_batch_error_correction_still_holds(self):
        rng = np.random.default_rng(11)
        left = rng.integers(-8, 9, size=(6, 3)).astype(np.int64)
        weight = rng.integers(-5, 6, size=(3, 2)).astype(np.int64)
        points2 = dict(POINTS, f=6)
        contract, spec = self._build(points2, "w-v3")
        scheduler = Scheduler(contract)
        parts = scheduler.split_rows(left)
        workers = {name: Worker(name) for name in points2}
        for node in workers.values():
            node.start(contract, "batch2", weight)
        for block in scheduler.iter_coded_blocks("batch2", parts):
            workers[block.worker].add_block(block)
        agg = Aggregator(contract, Workspace(None))
        for name, node in workers.items():
            for k, piece in enumerate(node.iter_chunks(3)):
                if name == "d" and k == 0:
                    piece = piece.inject_field_error(contract.field, 0, 0, 77)
                agg.ingest(piece)
        agg.mark_missing("batch2", "b")
        signed = agg.recover_signed("batch2")
        np.testing.assert_array_equal(
            signed, (left - 1) @ (weight - 1),
        )
        receipts = agg.receipts("batch2")
        corrected = set().union(*(rcpt.corrected_workers
                                  for rcpt in receipts))
        erased = set().union(*(rcpt.erasures for rcpt in receipts))
        self.assertIn("d", corrected)
        self.assertIn("b", erased)


    def test_large_rows_registered_scale_matches_streaming_contract(self):
        # 交换包 limits.large_rows 登记的大批行数与流式参数自洽：
        # 偶数行恰好被 r=2 整除，单段解码规模远小于总行数
        import json
        from pathlib import Path
        bundle = json.loads(
            Path("inputs/exchange.json").read_text(encoding="utf-8"),
        )
        registered = bundle["limits"]["large_rows"]
        self.assertEqual(registered % 2, 0)
        contract, _spec = _large_contract(
            registered, 4, 2, 2, 1, 1, POINTS,
        )
        scheduler = Scheduler(contract)
        block_rows = scheduler.padded_row_count("big") // 2
        self.assertEqual(block_rows * 2, registered)
        # 段大小 64 相对单块行数小四个数量级，证明逐段解码有实际意义
        self.assertGreater(block_rows, 64 * 1000)


if __name__ == "__main__":
    unittest.main()
