import math
import unittest

import tensorplay as tp
from tensorplay import sparse


def dense_from_coo(t):
    return t.to_dense() if hasattr(t, "to_dense") else tp.to_dense(t)


def make_coo():
    indices = tp.tensor([[0, 1], [2, 0]], dtype=tp.int64)
    values = tp.tensor([1.0, 2.0])
    return sparse.sparse_coo_tensor(indices, values, (3, 4))


class TestSparseCOO(unittest.TestCase):
    def test_construct_and_inference(self):
        indices = tp.tensor([[0, 1, 2], [3, 1, 0]], dtype=tp.int64)
        values = tp.tensor([4.0, 5.0, 6.0])
        # size=None infers from coordinate maxima
        s = sparse.sparse_coo_tensor(indices, values)
        self.assertEqual(tuple(s.shape), (3, 4))
        self.assertFalse(s.is_coalesced())
        self.assertTrue(s.is_sparse)
        self.assertFalse(s.is_sparse_csr())
        self.assertEqual(s._nnz() if hasattr(s, "_nnz") else s.nnz, 3)

    def test_public_naming(self):
        indices = tp.tensor([[0, 1], [1, 0]], dtype=tp.int64)
        values = tp.tensor([7.0, 8.0])
        s = sparse.sparse_coo_tensor(indices, values, [2, 2])
        self.assertTrue(hasattr(s, "values"))
        self.assertTrue(tp.equal(s.values(), values))
        self.assertEqual(s.layout, tp.sparse_coo)

    def test_coalesce_folds_duplicates(self):
        indices = tp.tensor([[0, 0, 1], [0, 0, 1]], dtype=tp.int64)
        values = tp.tensor([1.0, 2.0, 3.0])
        s = sparse.sparse_coo_tensor(indices, values, [2, 2])
        c = sparse.coalesce(s)
        self.assertTrue(c.is_coalesced())
        self.assertEqual(c.values().numel(), 2)
        dense = dense_from_coo(c)
        self.assertTrue(tp.allclose(
            dense, tp.tensor([[3.0, 0.0], [0.0, 3.0]])))


class TestSparseConversions(unittest.TestCase):
    def test_to_dense(self):
        indices = tp.tensor([[0, 1], [1, 0]], dtype=tp.int64)
        s = sparse.sparse_coo_tensor(indices, tp.tensor([5.0, 6.0]), [2, 2])
        self.assertTrue(tp.allclose(dense_from_coo(s), tp.tensor([[0.0, 5.0], [6.0, 0.0]])))

    @unittest.skipUnless(tp.cuda.is_available(), "requires CUDA")
    def test_cuda_to_dense_dispatch(self):
        indices = tp.tensor([[0, 1], [0, 1]], dtype=tp.int64, device="cuda")
        values = tp.tensor([1.0, 2.0], device="cuda")
        s = sparse.sparse_coo_tensor(indices, values, [2, 2])
        dense = sparse.to_dense(s)
        self.assertTrue(dense.device.is_cuda)
        self.assertTrue(tp.equal(dense, tp.tensor([[1.0, 0.0], [0.0, 2.0]], device="cuda")))


    def test_to_sparse_roundtrip(self):
        d = tp.tensor([[0.0, 2.0], [0.0, 0.0]])
        s = sparse.to_sparse(d)
        self.assertTrue(s.is_sparse)
        self.assertTrue(s.is_coalesced())
        self.assertTrue(tp.allclose(sparse.to_dense(s), d))

    def test_to_sparse_csr(self):
        d = tp.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [3.0, 4.0, 5.0]])
        s = sparse.to_sparse_csr(d)
        self.assertTrue(s.is_sparse_csr())
        self.assertEqual(s.layout, tp.sparse_csr)
        crow = s.crow_indices()
        col = s.col_indices()
        self.assertEqual(crow.tolist(), [0, 2, 2, 5])
        self.assertEqual(col.tolist(), [0, 2, 0, 1, 2])
        self.assertEqual(s.values().tolist(), [1.0, 2.0, 3.0, 4.0, 5.0])


class TestSparseMM(unittest.TestCase):
    def test_coo_mm(self):
        indices = tp.tensor([[0, 1], [0, 2]], dtype=tp.int64)
        s = sparse.sparse_coo_tensor(indices, tp.tensor([1.0, 2.0]), [2, 3])
        d = tp.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        out = sparse.mm(s, d)
        expect = tp.tensor([[1.0, 2.0], [10.0, 12.0]])
        self.assertTrue(out.is_sparse)
        self.assertTrue(tp.allclose(out.to_dense(), expect))

    def test_csr_mm(self):
        d0 = tp.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])
        s = sparse.to_sparse_csr(d0)
        d = tp.arange(6, dtype=tp.float32).reshape(3, 2)
        out = sparse.mm(s, d)
        # CSR x dense returns a dense result, matching the reference API.
        self.assertFalse(out.is_sparse)
        self.assertTrue(tp.allclose(out, tp.matmul(d0, d)))


class TestSparseSum(unittest.TestCase):
    def make_input(self):
        # [[1, 0], [0, 2]] plus a duplicate at (0, 0) folded by reduction.
        indices = tp.tensor([[0, 0, 1], [0, 0, 1]], dtype=tp.int64)
        values = tp.tensor([1.0, 0.5, 2.0])
        return sparse.sparse_coo_tensor(indices, values, [2, 2])

    def test_sum_all(self):
        s = self.make_input()
        total = sparse.sum(s)
        self.assertFalse(total.is_sparse)
        self.assertAlmostEqual(float(total), 3.5, places=6)

    def test_sum_all_dims_dense(self):
        s = self.make_input()
        out = sparse.sum(s, dim=[0, 1])
        self.assertFalse(out.is_sparse)
        self.assertAlmostEqual(float(out.reshape(-1)[0]), 3.5, places=6)

    def test_sum_partial_dim_is_sparse(self):
        s = self.make_input()
        out = sparse.sum(s, dim=[1])
        self.assertTrue(out.is_sparse)
        self.assertEqual(tuple(out.shape), (2,))
        dense = dense_from_coo(out)
        self.assertTrue(tp.allclose(dense, tp.tensor([1.5, 2.0])))

    def test_sum_dtype(self):
        s = self.make_input()
        out = sparse.sum(s, dtype=tp.float64)
        self.assertEqual(out.dtype, tp.float64)
        self.assertAlmostEqual(float(out), 3.5, places=6)


class TestSparseSoftmax(unittest.TestCase):
    def make_input(self):
        # [[11, 0, 14, 0, 15], [0, 22, 0, 24, 0]] with only stored entries.
        d = tp.tensor([[11.0, 0.0, 14.0, 0.0, 15.0],
                       [0.0, 22.0, 0.0, 24.0, 0.0]])
        return d, d.to_sparse().coalesce()

    def test_softmax_over_sparse_dim_runs_over_stored_entries(self):
        d, s = self.make_input()
        out = sparse.softmax(s, 1)
        self.assertTrue(out.is_sparse)
        self.assertEqual(out._nnz(), s._nnz())
        # unspecified entries act as negative infinities: a pool's softmax
        # runs over its stored coordinates only, and the output keeps the
        # input's sparsity pattern
        dense_ref = tp.softmax(d.to_dense().masked_fill(d == 0, float("-inf")), 1)
        dense_ref = tp.nan_to_num(dense_ref)
        self.assertTrue(tp.allclose(dense_from_coo(out), dense_ref))

    def test_softmax_keeps_empty_rows_unspecified(self):
        d = tp.tensor([[1.0, 2.0], [0.0, 0.0], [3.0, 4.0]])
        s = d.to_sparse().coalesce()
        out = sparse.softmax(s, 1)
        got = dense_from_coo(out).tolist()
        # a row without stored entries keeps no output coordinates
        self.assertEqual(got[1], [0.0, 0.0])
        e = math.exp(1.0)
        self.assertAlmostEqual(got[0][0], 1.0 / (1.0 + e), places=6)
        self.assertAlmostEqual(got[0][1], e / (1.0 + e), places=6)

    def test_softmax_dim_in_dense_part_uses_dense_path(self):
        idx = tp.tensor([[0, 0], [0, 1]], dtype=tp.int64)
        vals = tp.randn(2, 3)
        s = sparse.sparse_coo_tensor(idx, vals, (1, 2, 3))
        out = sparse.softmax(s, 2)
        self.assertTrue(tp.allclose(out.values(), tp.softmax(vals, 1)))

    def test_softmax_negative_dim(self):
        d, s = self.make_input()
        out = sparse.softmax(s, -1)
        dense_ref = tp.nan_to_num(
            tp.softmax(d.to_dense().masked_fill(d == 0, float("-inf")), 1))
        self.assertTrue(tp.allclose(dense_from_coo(out), dense_ref))

    def test_softmax_dtype(self):
        _, s = self.make_input()
        out = sparse.softmax(s, 1, dtype=tp.float64)
        self.assertEqual(out.dtype, tp.float64)

    def test_log_softmax_matches_stored_coordinates(self):
        d, s = self.make_input()
        out = sparse.log_softmax(s, 1)
        dense_ls = tp.log_softmax(d, 1).to_dense()
        coords = s._indices().tolist()
        vals = out.values().tolist()
        for n in range(s._nnz()):
            self.assertAlmostEqual(
                vals[n], float(dense_ls[coords[0][n]][coords[1][n]]), places=6)


class TestSparseBinaryOps(unittest.TestCase):
    def test_add_union(self):
        a = sparse.sparse_coo_tensor(
            tp.tensor([[0, 1], [0, 1]], dtype=tp.int64),
            tp.tensor([1.0, 2.0]), [2, 2])
        b = sparse.sparse_coo_tensor(
            tp.tensor([[0, 1], [0, 1]], dtype=tp.int64),
            tp.tensor([10.0, 20.0]), [2, 2])
        out = sparse.add(a, b)
        self.assertTrue(out.is_coalesced())
        self.assertTrue(tp.allclose(
            dense_from_coo(out), tp.tensor([[11.0, 0.0], [0.0, 22.0]])))

    def test_add_disjoint(self):
        a = sparse.sparse_coo_tensor(
            tp.tensor([[0], [0]], dtype=tp.int64), tp.tensor([1.0]), [2, 2])
        b = sparse.sparse_coo_tensor(
            tp.tensor([[1], [1]], dtype=tp.int64), tp.tensor([2.0]), [2, 2])
        out = sparse.add(a, b)
        self.assertTrue(tp.allclose(
            dense_from_coo(out), tp.tensor([[1.0, 0.0], [0.0, 2.0]])))

    def test_add_different_nnz(self):
        a = sparse.sparse_coo_tensor(
            tp.tensor([[0], [0]], dtype=tp.int64), tp.tensor([1.0]), [2, 2])
        b = sparse.sparse_coo_tensor(
            tp.tensor([[0, 1], [1, 0]], dtype=tp.int64),
            tp.tensor([2.0, 3.0]),
            [2, 2],
        )
        out = sparse.add(a, b)
        self.assertTrue(tp.allclose(
            dense_from_coo(out), tp.tensor([[1.0, 2.0], [3.0, 0.0]])))

    def test_mul_intersection(self):
        a = sparse.sparse_coo_tensor(
            tp.tensor([[0, 1, 1], [0, 1, 2]], dtype=tp.int64),
            tp.tensor([1.0, 2.0, 3.0]), [2, 3])
        b = sparse.sparse_coo_tensor(
            tp.tensor([[0, 1], [0, 2]], dtype=tp.int64),
            tp.tensor([10.0, 20.0]), [2, 3])
        out = sparse.mul(a, b)
        self.assertTrue(out.is_coalesced())
        dense = dense_from_coo(out)
        self.assertTrue(tp.allclose(
            dense, tp.tensor([[10.0, 0.0, 0.0], [0.0, 0.0, 60.0]])))

    def test_add_shape_mismatch_raises(self):
        a = sparse.sparse_coo_tensor(
            tp.tensor([[0], [0]], dtype=tp.int64), tp.tensor([1.0]), [2, 2])
        b = sparse.sparse_coo_tensor(
            tp.tensor([[0], [0]], dtype=tp.int64), tp.tensor([1.0]), [3, 3])
        with self.assertRaises(RuntimeError):
            sparse.add(a, b)


class TestSpdiags(unittest.TestCase):
    def test_negative_offsets(self):
        diagonals = tp.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0],
                               [6.0, 7.0, 8.0]])
        offsets = tp.tensor([0, -1, -2], dtype=tp.int64)
        s = sparse.spdiags(diagonals, offsets, (3, 3))
        self.assertEqual(s.values().tolist(), [0.0, 1.0, 2.0, 3.0, 4.0, 6.0])
        dense = dense_from_coo(s)
        self.assertTrue(tp.allclose(
            dense, tp.tensor([[0.0, 0.0, 0.0], [3.0, 1.0, 0.0],
                              [6.0, 4.0, 2.0]])))

    def test_positive_offsets(self):
        diagonals = tp.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0],
                               [1.0, 2.0, 3.0]])
        offsets = tp.tensor([0, 1, 2], dtype=tp.int64)
        s = sparse.spdiags(diagonals, offsets, (3, 3))
        dense = dense_from_coo(s)
        self.assertTrue(tp.allclose(
            dense, tp.tensor([[1.0, 2.0, 3.0], [0.0, 2.0, 3.0],
                              [0.0, 0.0, 3.0]])))

    def test_csr_layout(self):
        diagonals = tp.tensor([[1.0, 2.0, 3.0]])
        offsets = tp.tensor([0], dtype=tp.int64)
        s = sparse.spdiags(diagonals, offsets, (3, 3),
                           layout=tp.sparse_csr)
        self.assertTrue(s.is_sparse_csr())
        self.assertEqual(s.crow_indices().tolist(), [0, 1, 2, 3])

    def test_duplicate_offsets_raise(self):
        diagonals = tp.tensor([[1.0, 2.0], [1.0, 2.0]])
        offsets = tp.tensor([0, 0], dtype=tp.int64)
        with self.assertRaises(ValueError):
            sparse.spdiags(diagonals, offsets, (2, 2))


if __name__ == "__main__":
    unittest.main()


class TestSparseMetadata(unittest.TestCase):
    def test_indices_and_values_shapes(self):
        s = make_coo()
        self.assertEqual(tuple(s.indices().shape), (2, 2))
        self.assertEqual(tuple(s.values().shape), (2,))
        self.assertEqual(s.indices().dtype, tp.int64)
        self.assertEqual(s.values().dtype, tp.float32)

    def test_sparse_and_dense_dimensions(self):
        s = make_coo()
        self.assertEqual(s.sparse_dim(), 2)
        self.assertEqual(s.dense_dim(), 0)

    def test_clone_keeps_layout_and_values(self):
        s = make_coo()
        clone = s.clone()
        self.assertTrue(clone.is_sparse)
        self.assertTrue(tp.equal(clone.values(), s.values()))
        self.assertTrue(tp.allclose(clone.to_dense(), s.to_dense()))

    def test_to_cast_keeps_layout(self):
        s = make_coo()
        cast = s.to(tp.float64)
        self.assertEqual(cast.dtype, tp.float64)
        self.assertTrue(cast.is_sparse)
        self.assertTrue(tp.allclose(cast.to_dense(), s.to_dense().to(tp.float64)))

    def test_empty_coo_round_trip(self):
        s = sparse.sparse_coo_tensor(
            tp.empty(2, 0, dtype=tp.int64), tp.empty(0), (2, 2)
        )
        self.assertEqual(s._nnz(), 0)
        self.assertTrue(tp.equal(s.to_dense(), tp.zeros(2, 2)))


class TestSparseCoalesceDetails(unittest.TestCase):
    def test_coalesce_sorts_coordinates(self):
        s = sparse.sparse_coo_tensor(
            tp.tensor([[1, 0], [2, 0]], dtype=tp.int64),
            tp.tensor([3.0, 1.0]),
            (3, 4),
        )
        self.assertFalse(s.is_coalesced())
        coalesced = s.coalesce()
        self.assertTrue(coalesced.is_coalesced())
        self.assertEqual(coalesced.indices().tolist(), [[0, 1], [0, 2]])
        self.assertEqual(coalesced.values().tolist(), [1.0, 3.0])

    def test_coalesce_is_idempotent(self):
        coalesced = make_coo().coalesce()
        again = coalesced.coalesce()
        self.assertTrue(again.is_coalesced())
        self.assertTrue(tp.equal(again.values(), coalesced.values()))


class TestSparseLayouts(unittest.TestCase):
    def test_csr_round_trip(self):
        s = make_coo()
        csr = s.to_sparse_csr()
        self.assertTrue(csr.is_sparse_csr())
        self.assertEqual(tuple(csr.shape), (3, 4))
        self.assertTrue(tp.allclose(csr.to_dense(), s.to_dense()))
        self.assertTrue(tp.allclose(csr.to_sparse().to_dense(), s.to_dense()))

    def test_csr_crow_and_col_indices(self):
        dense = tp.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        csr = dense.to_sparse_csr()
        self.assertEqual(csr.crow_indices().tolist(), [0, 1, 2])
        self.assertEqual(csr.col_indices().tolist(), [0, 1])
        self.assertEqual(csr.values().tolist(), [1.0, 2.0])

    def test_csc_round_trip(self):
        dense = tp.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        csc = dense.to_sparse_csc()
        self.assertTrue(csc.is_sparse_csc())
        self.assertTrue(tp.allclose(csc.to_dense(), dense))

    def test_block_layouts_round_trip(self):
        dense = tp.arange(64, dtype=tp.float32).reshape(8, 8)
        self.assertTrue(tp.allclose(
            dense.to_sparse_bsr((2, 2)).to_dense(), dense))
        self.assertTrue(tp.allclose(
            dense.to_sparse_bsc((2, 2)).to_dense(), dense))

    def test_block_layout_requires_divisible_sizes(self):
        with self.assertRaises(RuntimeError):
            tp.ones(8, 8).to_sparse_bsr((3, 3))


class TestSparseArithmeticDetails(unittest.TestCase):
    def test_sparse_mm_with_dense(self):
        s = make_coo()
        dense = tp.ones(4, 2)
        got = sparse.mm(s, dense)
        expected = tp.tensor(s.to_dense().numpy() @ dense.numpy())
        self.assertTrue(tp.allclose(got.to_dense(), expected))

    def test_sparse_mm_requires_a_sparse_first_operand(self):
        with self.assertRaises(RuntimeError):
            sparse.mm(tp.ones(2, 3), make_coo())

    def test_scalar_multiply(self):
        s = make_coo()
        scaled = s * 2.0
        self.assertTrue(scaled.is_sparse)
        self.assertTrue(tp.allclose(scaled.to_dense(), s.to_dense() * 2.0))

    def test_sparse_add_matches_dense_add(self):
        a = make_coo()
        b = sparse.sparse_coo_tensor(
            tp.tensor([[1, 2], [1, 3]], dtype=tp.int64),
            tp.tensor([5.0, 6.0]),
            (3, 4),
        )
        got = sparse.add(a, b).to_dense()
        self.assertTrue(tp.allclose(got, a.to_dense() + b.to_dense()))

    def test_sparse_mul_matches_the_intersection(self):
        a = make_coo()
        b = sparse.sparse_coo_tensor(
            tp.tensor([[0, 2], [2, 3]], dtype=tp.int64),
            tp.tensor([5.0, 6.0]),
            (3, 4),
        )
        got = sparse.mul(a, b).to_dense()
        expected = tp.zeros(3, 4)
        expected[0, 2] = 5.0
        self.assertTrue(tp.allclose(got, expected))

    def test_sum_over_all_values(self):
        s = make_coo()
        self.assertTrue(tp.allclose(sparse.sum(s), tp.tensor(3.0)))

    def test_sum_over_a_sparse_dimension(self):
        s = make_coo()
        got = sparse.sum(s, dim=0)
        self.assertTrue(tp.allclose(got.to_dense(), s.to_dense().sum(0)))

    def test_sum_honours_the_dtype(self):
        s = make_coo()
        total = sparse.sum(s, dtype=tp.float64)
        self.assertEqual(total.dtype, tp.float64)
        self.assertTrue(tp.allclose(total, tp.tensor(3.0, dtype=tp.float64)))


class TestSparseValidation(unittest.TestCase):
    def test_indices_must_be_two_dimensional(self):
        with self.assertRaises(ValueError):
            sparse.sparse_coo_tensor(tp.tensor([0, 1]), tp.tensor([1.0]), (2, 2))

    def test_values_must_match_the_index_count(self):
        with self.assertRaises(ValueError):
            sparse.sparse_coo_tensor(
                tp.tensor([[0], [0]], dtype=tp.int64), tp.tensor([1.0, 2.0]), (2, 2)
            )

    def test_indices_must_be_integral(self):
        with self.assertRaises(TypeError):
            sparse.sparse_coo_tensor(
                tp.tensor([[0.0], [0.0]]), tp.tensor([1.0]), (2, 2)
            )
