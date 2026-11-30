"""调度编码、工作端 BMM、聚合恢复与部署的端到端测试。"""

import json
import unittest
from pathlib import Path

import numpy as np

from coded_bmm.aggregator import (
    Aggregator,
    BoundaryShapeError,
    ToleranceNotMet,
    signed_residues,
)
from coded_bmm.coding import Scheduler, Worker, shift_left, shift_right
from coded_bmm.contract import Contract, ItemContract, range_bound
from coded_bmm.decoder import DecodeConflict
from coded_bmm.deployment import DeploymentView
from coded_bmm.exchange import load_contract, run_bundle
from coded_bmm.piece import Piece, piece_identity
from coded_bmm.workspace import Workspace, WorkspaceLimit

P = 65537
POINTS = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}


def make_contract(left, right, *, zeros=(0, 0), r=2, s=1, e=1,
                  active_cols=None, weight_id="w", item_id="it",
                  clip=(-100, 100), scale=(0.5, 0.25), signed_cap=32767):
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    active = active_cols or left.shape[1]
    bound = range_bound(
        int(np.max(np.abs(left))), int(np.max(np.abs(right))),
        zeros[0], zeros[1], active,
    )
    spec = ItemContract(
        item_id=item_id, weight_id=weight_id,
        rows=left.shape[0], cols_left=left.shape[1],
        cols_right=right.shape[1],
        zero_left=zeros[0], zero_right=zeros[1],
        scale_left=scale[0], scale_right=scale[1],
        clip_min=clip[0], clip_max=clip[1],
        active_cols=active, bound=bound, signed_cap=signed_cap,
    )
    return Contract.build(P, POINTS, r, s, e, [spec], signed_cap), spec


def produce_pieces(contract, item_id, left, right, active=None):
    scheduler = Scheduler(contract)
    parts = scheduler.split_rows(np.asarray(left, dtype=np.int64))
    block_rows = parts[0].shape[0]
    pieces = {}
    for worker in contract.points:
        node = Worker(worker)
        node.start(contract, item_id, np.asarray(right, dtype=np.int64), active)
        for block in scheduler.iter_coded_blocks(item_id, parts, active):
            if block.worker == worker:
                node.add_block(block)
        pieces[worker] = list(node.iter_chunks(block_rows))
    return pieces, block_rows


def feed(agg, pieces, *, skip=(), errors=(), wrong_weights=()):
    """errors: (worker, chunk, row, col, delta)。"""
    for worker, chunks in pieces.items():
        if worker in skip:
            agg.mark_missing(chunks[0].item_id, worker)
            continue
        for k, piece in enumerate(chunks):
            if worker in wrong_weights:
                object.__setattr__(piece, "weight_id", wrong_weights[worker])
                object.__setattr__(piece, "identity",
                                   piece.recompute_identity())
            for (w, ck, r, c, delta) in errors:
                if w == worker and ck == k:
                    piece = piece.inject_field_error(
                        agg.fld, r, c, delta,
                    )
            agg.ingest(piece)


class ShiftTests(unittest.TestCase):
    def test_shift_with_zeros_and_mask(self):
        fld = __import__("coded_bmm.field", fromlist=["Field"]).Field(P)
        block = np.array([[2, 5, -1]], dtype=np.int64)
        out = shift_left(block, 2, fld, np.array([True, False, True]))
        np.testing.assert_array_equal(
            out[0], [(2 - 2) % P, 0, (-1 - 2) % P],
        )
        right = np.array([[1], [2], [3]], dtype=np.int64)
        rout = shift_right(right, -1, fld, np.array([True, False, True]))
        np.testing.assert_array_equal(rout[:, 0], [2, 0, 4])


class CleanRecoveryTests(unittest.TestCase):
    def test_full_quorum_matches_plain_bmm(self):
        left = [[2, 5, -1], [0, 1, 7], [-2, 6, 5], [9, -7, 4]]
        right = [[1, 2], [0, -3], [6, 8]]
        contract, spec = make_contract(left, right)
        pieces, _ = produce_pieces(contract, "it", left, right)
        agg = Aggregator(contract, Workspace(None))
        feed(agg, pieces)
        got = agg.recover_signed("it")
        expect = (np.asarray(left) @ np.asarray(right)).astype(np.int64)
        np.testing.assert_array_equal(got, expect)

    def test_zero_points_and_active_columns(self):
        left = [[2, 5, -1], [0, 1, 7], [-2, 6, 5], [9, -7, 4]]
        right = [[1, 2], [0, -3], [6, 8]]
        zeros = (2, -1)
        mask = np.array([True, False, True])
        contract, spec = make_contract(
            left, right, zeros=zeros, active_cols=3,
        )
        pieces, _ = produce_pieces(contract, "it", left, right, mask)
        agg = Aggregator(contract, Workspace(None))
        feed(agg, pieces)
        got = agg.recover_signed("it")
        lp = (np.asarray(left) - zeros[0])
        lp[:, ~mask] = 0
        rp = (np.asarray(right) - zeros[1])
        rp[~mask, :] = 0
        np.testing.assert_array_equal(got, lp @ rp)

    def test_padding_rows_are_zero_and_not_delivered(self):
        # 5 行、r=2：调度器补 1 个域零行到 6 行，补齐行不交付为真实数据
        left5 = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]],
                         dtype=np.int64)
        right = np.array([[1], [1]], dtype=np.int64)
        left6 = np.vstack([left5, np.zeros((1, 2), dtype=np.int64)])
        spec6 = ItemContract(
            item_id="it", weight_id="w", rows=6, cols_left=2, cols_right=1,
            zero_left=0, zero_right=0, scale_left=1.0, scale_right=1.0,
            clip_min=-1000, clip_max=1000, active_cols=2,
            bound=range_bound(10, 1, 0, 0, 2), signed_cap=32767,
        )
        contract = Contract.build(P, POINTS, 2, 0, 0, [spec6], 32767)
        scheduler = Scheduler(contract)
        parts = scheduler.split_rows(left6)
        self.assertEqual(parts[0].shape[0], 3)
        self.assertEqual(parts[1].shape[0], 3)
        # 最后一块的补齐行是域零
        np.testing.assert_array_equal(parts[1][-1], np.zeros(2))
        pieces = {}
        for worker in contract.points:
            node = Worker(worker)
            node.start(contract, "it", right)
            for block in scheduler.iter_coded_blocks("it", parts):
                if block.worker == worker:
                    node.add_block(block)
            pieces[worker] = list(node.iter_chunks(3))
        agg = Aggregator(contract, Workspace(None))
        feed(agg, pieces)
        got = agg.recover_signed("it")
        np.testing.assert_array_equal(got, left6 @ right)
        # 补齐位置确实还原为零
        np.testing.assert_array_equal(got[-1], np.zeros(1))


class ErasureAndErrorTests(unittest.TestCase):
    def setUp(self):
        self.left = [[2, 5, -1], [0, 1, 7], [-2, 6, 5], [9, -7, 4]]
        self.right = [[1, 2], [0, -3], [6, 8]]

    def test_single_erasure_recovers(self):
        contract, _ = make_contract(self.left, self.right)
        pieces, _ = produce_pieces(contract, "it", self.left, self.right)
        agg = Aggregator(contract, Workspace(None))
        feed(agg, pieces, skip=("c",))
        got = agg.recover_signed("it")
        np.testing.assert_array_equal(
            got, np.asarray(self.left) @ np.asarray(self.right),
        )
        for receipt in agg.receipts("it"):
            self.assertEqual(receipt.mode, "erasure-interpolation")
            self.assertIn("c", receipt.erasures)

    def test_single_error_corrected_and_located(self):
        contract, _ = make_contract(self.left, self.right)
        pieces, block_rows = produce_pieces(
            contract, "it", self.left, self.right,
        )
        agg = Aggregator(contract, Workspace(None))
        feed(agg, pieces, skip=("c",),
             errors=[("d", 0, 0, 1, 312)])
        got = agg.recover_signed("it")
        np.testing.assert_array_equal(
            got, np.asarray(self.left) @ np.asarray(self.right),
        )
        receipts = agg.receipts("it")
        hit = [r for r in receipts if r.corrected_workers]
        self.assertTrue(hit)
        self.assertIn("d", hit[0].corrected_workers)
        self.assertEqual(hit[0].mode, "error-corrected")

    def test_wrong_weights_counted_as_erasure(self):
        contract, _ = make_contract(self.left, self.right)
        pieces, _ = produce_pieces(contract, "it", self.left, self.right)
        agg = Aggregator(contract, Workspace(None))
        feed(agg, pieces, wrong_weights={"d": "w-OTHER"})
        got = agg.recover_signed("it")
        np.testing.assert_array_equal(
            got, np.asarray(self.left) @ np.asarray(self.right),
        )
        self.assertIn("d", agg.receipts("it")[0].erasures)

    def test_too_many_errors_raises_conflict_with_workers(self):
        contract, _ = make_contract(self.left, self.right, e=1)
        pieces, _ = produce_pieces(contract, "it", self.left, self.right)
        agg = Aggregator(contract, Workspace(None))
        # 两个工作端同时出错，超过 max_errors=1（无删除，u=5, r=2）
        feed(agg, pieces,
             errors=[("b", 0, 0, 0, 7), ("d", 0, 0, 0, 9)])
        with self.assertRaises(DecodeConflict) as ctx:
            agg.recover_signed("it")
        self.assertTrue(ctx.exception.mismatched_workers)
        self.assertTrue(ctx.exception.row_offsets)

    def test_formal_read_blocked_until_tolerance_met(self):
        contract, _ = make_contract(self.left, self.right, s=1, e=1)
        pieces, _ = produce_pieces(contract, "it", self.left, self.right)
        agg = Aggregator(contract, Workspace(None))
        # 只到 3 个工作端：u=3 < r+2e=4，早期可插值但不能正式批准
        for worker in ("a", "b", "d"):
            for piece in pieces[worker]:
                agg.ingest(piece)
        status = agg.region_status("it", 0)
        self.assertEqual(status.status, "recoverable")
        with self.assertRaises(ToleranceNotMet):
            agg.read_region("it", 0)
        # 降级读取在零错误自洽时放行，并标明来源
        decoded = agg.read_region("it", 0, allow_degraded=True)
        self.assertEqual(decoded.coeffs.shape[0], 2)

    def test_duplicate_conflicting_pieces_both_reported(self):
        contract, _ = make_contract(self.left, self.right)
        pieces, _ = produce_pieces(contract, "it", self.left, self.right)
        agg = Aggregator(contract, Workspace(None))
        feed(agg, pieces, skip=("c",))
        # 再上报一个 d 的矛盾分片
        bad = pieces["d"][0].inject_field_error(agg.fld, 0, 0, 5)
        agg.ingest(bad)
        status = agg.region_status("it", 0)
        self.assertIn("d", status.conflicting_workers)
        # d 被搁置为已知删除后，剩余 a,b,e 仍满足 r=2，可降级恢复
        decoded = agg.read_region("it", 0, allow_degraded=True)
        self.assertIn("d", decoded.erasures)


class BoundaryAndIdentityTests(unittest.TestCase):
    def setUp(self):
        self.left = [[2, 5, -1], [0, 1, 7], [-2, 6, 5], [9, -7, 4]]
        self.right = [[1, 2], [0, -3], [6, 8]]
        self.contract, _ = make_contract(self.left, self.right)
        self.pieces, _ = produce_pieces(
            self.contract, "it", self.left, self.right,
        )

    def test_identity_tampering_detected(self):
        agg = Aggregator(self.contract, Workspace(None))
        p = self.pieces["a"][0]
        tampered = Piece(
            item_id=p.item_id, weight_id=p.weight_id, worker=p.worker,
            point=p.point, row_offset=p.row_offset, rows=p.rows,
            residues=(p.residues + 1) % P, identity=p.identity,
        )
        with self.assertRaises(Exception):
            agg.ingest(tampered)

    def test_identity_is_recomputable(self):
        p = self.pieces["a"][0]
        self.assertEqual(
            p.identity,
            piece_identity(
                p.item_id, p.weight_id, p.worker, p.point,
                p.row_offset, p.residues,
            ),
        )

    def test_unknown_worker_rejected(self):
        agg = Aggregator(self.contract, Workspace(None))
        p = self.pieces["a"][0]
        rogue = Piece(
            item_id=p.item_id, weight_id=p.weight_id, worker="zzz",
            point=99, row_offset=p.row_offset, rows=p.rows,
            residues=p.residues,
            identity=piece_identity(
                p.item_id, p.weight_id, "zzz", 99, p.row_offset, p.residues,
            ),
        )
        with self.assertRaises(Exception):
            agg.ingest(rogue)

    def test_wrong_shape_reports_row_offset(self):
        agg = Aggregator(self.contract, Workspace(None))
        p = self.pieces["a"][0]
        # 跨度 3 超过物理块高 2，且偏移 0 无法与块边界对齐
        bad = Piece(
            item_id=p.item_id, weight_id=p.weight_id, worker=p.worker,
            point=p.point, row_offset=0, rows=3,
            residues=np.zeros((3, p.residues.shape[1]),
                              dtype=np.int64),
            identity="",
        )
        object.__setattr__(bad, "identity", bad.recompute_identity())
        with self.assertRaises(BoundaryShapeError) as ctx:
            agg.ingest(bad)
        self.assertIn(0, ctx.exception.row_offsets)


class WorkspaceTests(unittest.TestCase):
    def test_budget_enforced(self):
        ws = Workspace(10)
        ws.charge(8)
        with self.assertRaises(WorkspaceLimit):
            ws.charge(3)
        ws.release(8)
        self.assertEqual(ws.active, 0)
        self.assertEqual(ws.peak, 8)

    def test_exchange_bundle_respects_registered_budget(self):
        bundle = json.loads(Path("inputs/exchange.json").read_text(
            encoding="utf-8"))
        ws = Workspace(bundle["limits"]["workspace_cells"])
        outcomes = run_bundle(bundle, ws)
        self.assertTrue(all(o.approved for o in outcomes.values()))
        self.assertLessEqual(ws.peak, bundle["limits"]["workspace_cells"])


class SignedMappingTests(unittest.TestCase):
    def test_negative_residue_mapping(self):
        got = signed_residues(np.array([P - 5, 0, 7]), 100, P)
        np.testing.assert_array_equal(got, [-5, 0, 7])

    def test_overflow_refuses_wraparound(self):
        # 代表元 P-1 映射为 -1，但 bound=0 时必须拒绝，不得解释成负数
        with self.assertRaises(OverflowError):
            signed_residues(np.array([P - 1]), 0, P)


class DeploymentTests(unittest.TestCase):
    def test_scale_clip_and_fallback_text(self):
        left = [[2, 5, -1], [0, 1, 7], [-2, 6, 5], [9, -7, 4]]
        right = [[1, 2], [0, -3], [6, 8]]
        contract, spec = make_contract(
            left, right, zeros=(2, -1), clip=(-6, 6),
            scale=(0.25, 0.125),
        )
        pieces, _ = produce_pieces(contract, "it", left, right)
        agg = Aggregator(contract, Workspace(None))
        feed(agg, pieces, skip=("c",))
        view = DeploymentView(agg)
        deployed = view.deploy_item("it")
        signed = agg.recover_signed("it")
        scaled = np.rint(
            signed.astype(np.float64) * spec.scale_left * spec.scale_right
        ).astype(np.int64)
        np.testing.assert_array_equal(
            deployed, np.clip(scaled, spec.clip_min, spec.clip_max),
        )
        region = view.deploy_region("it", 0)
        self.assertIn("c", region.fallback)


class ExchangeBundleTests(unittest.TestCase):
    def setUp(self):
        self.bundle = json.loads(Path("inputs/exchange.json").read_text(
            encoding="utf-8"))

    def test_bundle_values_match_plain_bmm(self):
        outcomes = run_bundle(self.bundle, Workspace(None))
        for raw in self.bundle["items"]:
            outcome = outcomes[raw["id"]]
            self.assertTrue(outcome.approved)
            z = raw["zeros"]
            lp = np.asarray(raw["left"]) - z[0]
            rp = np.asarray(raw["right"]) - z[1]
            np.testing.assert_array_equal(outcome.signed, lp @ rp)

    def test_bundle_bin1_corrects_error_and_erasure(self):
        outcomes = run_bundle(self.bundle, Workspace(None))
        receipts = outcomes["bin-1"].receipts
        corrected = set().union(*(r.corrected_workers for r in receipts))
        erased = set().union(*(r.erasures for r in receipts))
        self.assertIn("d", corrected)
        self.assertIn("c", erased)

    def test_bundle_bin2_wrong_weights_is_erasure(self):
        outcomes = run_bundle(self.bundle, Workspace(None))
        receipts = outcomes["bin-2"].receipts
        self.assertTrue(any("d" in r.erasures for r in receipts))


if __name__ == "__main__":
    unittest.main()
