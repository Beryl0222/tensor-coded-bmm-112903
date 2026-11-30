"""模域运算与公开合同校验测试。"""

import unittest

import numpy as np

from coded_bmm.contract import Contract, ContractError, ItemContract, range_bound
from coded_bmm.field import Field, InconsistentSystem


def _spec(**over):
    base = dict(
        item_id="it",
        weight_id="w",
        rows=4,
        cols_left=3,
        cols_right=2,
        zero_left=0,
        zero_right=0,
        scale_left=0.5,
        scale_right=0.25,
        clip_min=-10,
        clip_max=10,
        active_cols=3,
        bound=100,
        signed_cap=32767,
    )
    base.update(over)
    return ItemContract(**base)


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.f = Field(65537)

    def test_primality(self):
        self.assertTrue(Field.is_prime(65537))
        self.assertTrue(Field.is_prime(2))
        self.assertFalse(Field.is_prime(65536))
        self.assertFalse(Field.is_prime(1))

    def test_non_prime_rejected(self):
        with self.assertRaises(ValueError):
            Field(65536)

    def test_inverse_roundtrip(self):
        for x in (1, 2, 3, 65536, 12345):
            self.assertEqual(self.f.inv(x) * x % self.f.p, 1)
        with self.assertRaises(ZeroDivisionError):
            self.f.inv(0)

    def test_batch_inv(self):
        x = np.array([1, 7, 100, 65536], dtype=np.int64)
        got = self.f.batch_inv(x)
        np.testing.assert_array_equal((got * x) % self.f.p, np.ones(4))

    def test_solve_known_system(self):
        a = np.array([[1, 2], [3, 4]], dtype=np.int64)
        b = np.array([5, 11], dtype=np.int64)
        x = self.f.solve(a, b)
        np.testing.assert_array_equal(a @ x % self.f.p, b)

    def test_solve_batched_rhs(self):
        a = np.array([[1, 2], [3, 5]], dtype=np.int64)
        b = np.eye(2, dtype=np.int64)
        inv = self.f.solve(a, b)
        np.testing.assert_array_equal(
            a @ inv % self.f.p, np.eye(2, dtype=np.int64)
        )

    def test_solve_inconsistent(self):
        a = np.array([[1, 1], [2, 2]], dtype=np.int64)
        b = np.array([1, 3], dtype=np.int64)
        with self.assertRaises(InconsistentSystem):
            self.f.solve(a, b)

    def test_mat_mul_matches_naive(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0, self.f.p, size=(7, 1100))
        b = rng.integers(0, self.f.p, size=(1100, 5))
        got = self.f.mat_mul(a, b)
        expect = np.array([
            [sum(int(a[i, k]) * int(b[k, j]) for k in range(1100)) % self.f.p
             for j in range(5)]
            for i in range(7)
        ], dtype=np.int64)
        np.testing.assert_array_equal(got, expect)

    def test_poly_eval_and_roots(self):
        # (x-1)(x-2) = x^2 - 3x + 2
        g = self.f.poly_from_roots(np.array([1, 2]))
        np.testing.assert_array_equal(g, np.array([2, -3 % self.f.p, 1]))
        vals = self.f.eval_poly(g, np.array([1, 2, 3]))
        np.testing.assert_array_equal(vals, np.array([0, 0, 2]))

    def test_poly_divmod(self):
        # (x^2 - 1) / (x - 1) = x + 1, remainder 0
        q, rem = self.f.poly_divmod(
            np.array([-1 % self.f.p, 0, 1]),
            np.array([-1 % self.f.p, 1]),
        )
        np.testing.assert_array_equal(q, np.array([1, 1]))
        self.assertEqual(rem.size, 0)


class ContractTests(unittest.TestCase):
    def _points(self, n=5):
        return {chr(ord("a") + i): i + 1 for i in range(n)}

    def test_build_ok(self):
        c = Contract.build(65537, self._points(), 2, 1, 1, [_spec()], 32767)
        self.assertEqual(c.worker_count, 5)
        self.assertEqual(c.point_of("c"), 3)

    def test_point_capacity_rule(self):
        # n >= r + 2e + s
        with self.assertRaises(ContractError):
            Contract.build(65537, self._points(4), 2, 1, 1, [_spec()], 32767)

    def test_duplicate_points_rejected(self):
        pts = {"a": 1, "b": 1}
        with self.assertRaises(ContractError):
            Contract.build(65537, pts, 1, 0, 0, [_spec()], 32767)

    def test_zero_point_rejected(self):
        with self.assertRaises(ContractError):
            Contract.build(65537, {"a": 0, "b": 1}, 1, 0, 0, [_spec()], 32767)

    def test_row_part_divisibility(self):
        with self.assertRaises(ContractError):
            Contract.build(
                65537, self._points(), 3, 0, 0, [_spec(rows=4)], 32767,
            )

    def test_active_cols_bounds(self):
        with self.assertRaises(ContractError):
            Contract.build(
                65537, self._points(), 2, 0, 0,
                [_spec(active_cols=0)], 32767,
            )
        with self.assertRaises(ContractError):
            Contract.build(
                65537, self._points(), 2, 0, 0,
                [_spec(active_cols=4)], 32767,
            )

    def test_signed_cap_field_too_small(self):
        # p 必须 >= 2*signed_cap+1
        with self.assertRaises(ContractError):
            Contract.build(7, self._points(), 2, 0, 0, [_spec()], 100)

    def test_bound_over_signed_cap_rejected(self):
        with self.assertRaises(ContractError):
            Contract.build(
                65537, self._points(), 2, 0, 0,
                [_spec(bound=40000)], 32767,
            )

    def test_bound_requires_field_wide_enough(self):
        # bound 合法但 2*bound+1 > p：绕回值无法与负数区分
        with self.assertRaises(ContractError):
            Contract.build(
                101, self._points(), 2, 0, 0,
                [_spec(bound=60, signed_cap=32767)], 32767,
            )

    def test_range_bound_formula(self):
        # active=3, 因子绝对值上界 (5+2)=7 与 (4+1)=5
        b = range_bound(5, 4, 2, 1, 3)
        self.assertEqual(b, 3 * 7 * 5)

    def test_duplicate_item_id_rejected(self):
        with self.assertRaises(ContractError):
            Contract.build(
                65537, self._points(), 2, 0, 0,
                [_spec(), _spec()], 32767,
            )


if __name__ == "__main__":
    unittest.main()
