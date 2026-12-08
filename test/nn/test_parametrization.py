"""Tests for the parametrization mechanism and its built-in constraints.

The mechanism tests exercise registration, chaining, caching, assignment
through ``right_inverse``, validation and both removal modes.  The numeric
tests compare the constrained weights, the forward pass and the gradients with
references written directly in NumPy, so they do not depend on another
framework.
"""

import copy
import pickle
import unittest

import numpy as np

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.utils.parametrize as P
import tensorplay.nn.utils.parametrizations as PZ


class Symmetric(nn.Module):
    def forward(self, X):
        return X.triu() + X.triu(1).T

    def right_inverse(self, A):
        return A.triu()


class NoOp(nn.Module):
    def forward(self, X):
        return X


def _qr_q(matrix):
    """Q part of the QR decomposition, with positive diagonal signs."""
    wide = matrix.shape[-2] < matrix.shape[-1]
    if wide:
        matrix = matrix.T
    q, r = np.linalg.qr(matrix)
    q = q * np.sign(np.diag(r))
    return q.T if wide else q


class TestParametrizeMechanism(unittest.TestCase):
    def test_register_and_forward_uses_parametrized_value(self):
        tp.manual_seed(0)
        m = nn.Linear(4, 4)
        w0 = m.weight.detach().clone()
        P.register_parametrization(m, "weight", Symmetric())
        self.assertTrue(P.is_parametrized(m))
        self.assertTrue(P.is_parametrized(m, "weight"))
        self.assertFalse(P.is_parametrized(m, "bias"))
        self.assertEqual(type(m).__name__, "ParametrizedLinear")
        # The stored original is the right_inverse of the initial weight.
        self.assertTrue(
            tp.allclose(m.parametrizations.weight.original, w0.triu(), atol=1e-7)
        )
        self.assertTrue(tp.allclose(m.weight, m.weight.T, atol=1e-7))

        x = tp.randn(3, 4)
        out = m(x)
        expected = (
            x @ m.parametrizations.weight.original.triu()
            + x @ m.parametrizations.weight.original.triu(1).T
            + m.bias
        )
        self.assertTrue(tp.allclose(out, expected, atol=1e-6))

    def test_gradient_flows_through_parametrization(self):
        tp.manual_seed(1)
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        self.assertTrue(m.parametrizations.weight.original.requires_grad)
        out = m(tp.randn(3, 4))
        out.sum().backward()
        self.assertIsNotNone(m.parametrizations.weight.original.grad)
        self.assertTrue(bool((m.parametrizations.weight.original.grad != 0).any()))

    def test_chained_parametrizations(self):
        tp.manual_seed(2)
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        P.register_parametrization(m, "weight", NoOp())
        self.assertEqual(len(m.parametrizations.weight), 2)
        self.assertTrue(tp.allclose(m.weight, m.weight.T, atol=1e-7))
        out = m(tp.randn(2, 4))
        out.sum().backward()
        self.assertIsNotNone(m.parametrizations.weight.original.grad)

    def test_nested_parametrizations_apply_in_registration_order(self):
        class Double(nn.Module):
            def forward(self, X):
                return 2.0 * X

        tp.manual_seed(3)
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        P.register_parametrization(m, "weight", Double())
        original = m.parametrizations.weight.original
        expected = 2.0 * (original.triu() + original.triu(1).T)
        self.assertTrue(tp.allclose(m.weight, expected, atol=1e-6))

    def test_cached_returns_same_object(self):
        tp.manual_seed(3)
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        with P.cached():
            a = m.weight
            b = m.weight
            self.assertIs(a, b)
        # Without the context manager every access recomputes.
        c = m.weight
        d = m.weight
        self.assertIsNot(c, a)
        self.assertIsNot(c, d)

    def test_cache_discarded_on_exit(self):
        tp.manual_seed(3)
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        with P.cached():
            a = m.weight
        with P.cached():
            b = m.weight
        self.assertIsNot(a, b)

    def test_cached_gives_independent_tensors_per_module(self):
        source = nn.Linear(5, 5)
        target = nn.Linear(5, 5)
        P.register_parametrization(source, "weight", Symmetric())
        P.transfer_parametrizations_and_params(source, target)

        with P.cached():
            first = source.weight
            again = source.weight
            transferred = target.weight

        self.assertIs(first, again)
        self.assertIsNot(first, transferred)
        self.assertTrue(tp.allclose(first, transferred, atol=1e-7))

    def test_remove_parametrized(self):
        tp.manual_seed(4)
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        current = m.weight.detach().clone()
        param_id = id(m.parametrizations.weight.original)
        P.remove_parametrizations(m, "weight")
        self.assertFalse(P.is_parametrized(m))
        self.assertIn("weight", m._parameters)
        self.assertEqual(type(m).__name__, "Linear")
        self.assertNotIn("parametrizations", m._modules)
        self.assertTrue(tp.allclose(m.weight, current, atol=1e-7))
        # The parameter object is reused so optimizer state survives.
        self.assertEqual(id(m.weight), param_id)

    def test_remove_unparametrized(self):
        tp.manual_seed(4)
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        original = m.parametrizations.weight.original.detach().clone()
        P.remove_parametrizations(m, "weight", leave_parametrized=False)
        self.assertFalse(P.is_parametrized(m))
        self.assertTrue(tp.allclose(m.weight, original, atol=1e-7))

    def test_remove_not_parametrized_raises(self):
        m = nn.Linear(4, 4)
        with self.assertRaises(ValueError):
            P.remove_parametrizations(m, "weight")

    def test_remove_sequence_parametrization(self):
        tp.manual_seed(5)
        m = nn.Linear(4, 3)
        PZ.weight_norm(m, "weight")
        with self.assertRaises(ValueError):
            P.remove_parametrizations(m, "weight", leave_parametrized=False)
        P.remove_parametrizations(m, "weight")
        self.assertIn("weight", m._parameters)

    def test_assignment_uses_right_inverse(self):
        tp.manual_seed(6)
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        A = tp.rand(4, 4)
        A = A + A.T
        m.weight = A
        self.assertTrue(tp.allclose(m.weight, A, atol=1e-6))

    def test_assignment_without_right_inverse_raises(self):
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", NoOp())
        with self.assertRaisesRegex(RuntimeError, "does not implement right_inverse"):
            m.weight = tp.randn(4, 4)

    def test_two_instances_are_independent(self):
        a = nn.Linear(2, 2)
        b = nn.Linear(2, 2)
        P.register_parametrization(a, "weight", Symmetric())
        P.register_parametrization(b, "weight", Symmetric())
        self.assertIsNot(type(a), type(b))
        P.remove_parametrizations(a, "weight")
        self.assertTrue(P.is_parametrized(b))
        self.assertFalse(P.is_parametrized(a))

    def test_register_on_buffer(self):
        module = nn.BatchNorm2d(3)
        P.register_parametrization(module, "running_mean", NoOp())
        self.assertTrue(P.is_parametrized(module, "running_mean"))
        self.assertIn(
            "parametrizations.running_mean.original", module.state_dict()
        )
        self.assertEqual(tuple(module.running_mean.shape), (3,))

    def test_register_second_tensor_keeps_first(self):
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        P.register_parametrization(m, "bias", NoOp())
        self.assertTrue(P.is_parametrized(m, "weight"))
        self.assertTrue(P.is_parametrized(m, "bias"))
        self.assertEqual(len(m.parametrizations), 2)
        P.remove_parametrizations(m, "weight")
        self.assertTrue(P.is_parametrized(m, "bias"))
        self.assertFalse(P.is_parametrized(m, "weight"))

    def test_state_dict_layout_and_roundtrip(self):
        tp.manual_seed(7)
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        sd = m.state_dict()
        self.assertIn("parametrizations.weight.original", sd)
        self.assertNotIn("weight", sd)
        m.load_state_dict(sd)

    def test_register_on_missing_tensor_raises(self):
        m = nn.Linear(4, 4)
        with self.assertRaises(ValueError):
            P.register_parametrization(m, "nonexistent", Symmetric())

    def test_training_mode_propagates(self):
        m = nn.Linear(4, 4)
        m.eval()
        P.register_parametrization(m, "weight", Symmetric())
        self.assertFalse(m.parametrizations.weight[0].training)
        m.train()
        self.assertTrue(m.parametrizations.weight[0].training)
        m.eval()
        self.assertFalse(m.parametrizations.weight[0].training)

    def test_deepcopy_and_pickle(self):
        tp.manual_seed(8)
        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", Symmetric())
        mc = copy.deepcopy(m)
        self.assertTrue(P.is_parametrized(mc))
        self.assertTrue(tp.allclose(mc.weight, m.weight, atol=1e-7))
        with self.assertRaises(RuntimeError):
            pickle.dumps(m)

    def test_type_before_parametrizations(self):
        m = nn.Linear(4, 4)
        self.assertIs(P.type_before_parametrizations(m), nn.Linear)
        P.register_parametrization(m, "weight", Symmetric())
        self.assertIs(P.type_before_parametrizations(m), nn.Linear)

    def test_transfer_parametrizations_and_params(self):
        tp.manual_seed(9)
        src = nn.Linear(4, 4)
        P.register_parametrization(src, "weight", Symmetric())
        dst = nn.Linear(4, 4)
        P.transfer_parametrizations_and_params(src, dst)
        self.assertTrue(P.is_parametrized(dst, "weight"))
        self.assertTrue(tp.allclose(src.weight, dst.weight, atol=1e-7))
        # The source keeps its registration; removing one side is independent.
        P.remove_parametrizations(dst, "weight")
        self.assertFalse(P.is_parametrized(dst, "weight"))
        self.assertTrue(P.is_parametrized(src, "weight"))

    def test_transfer_one_tensor_only(self):
        class AddOne(nn.Module):
            def forward(self, X):
                return X + 1.0

            def right_inverse(self, X):
                return X - 1.0

        src = nn.Linear(3, 3)
        P.register_parametrization(src, "weight", AddOne())
        P.register_parametrization(src, "bias", AddOne())
        dst = nn.Linear(3, 3)

        P.transfer_parametrizations_and_params(src, dst, "weight")

        self.assertTrue(P.is_parametrized(dst, "weight"))
        self.assertFalse(P.is_parametrized(dst, "bias"))
        self.assertTrue(tp.allclose(dst.weight, src.weight, atol=1e-6))

    def test_multiple_inputs_parametrization(self):
        class RankOne(nn.Module):
            def forward(self, x, y):
                return x.unsqueeze(-1) @ y.unsqueeze(-2)

            def right_inverse(self, Z):
                U, S, Vh = tp.linalg.svd(Z, full_matrices=False)
                s = S[0].sqrt()
                return U[:, 0] * s, Vh[0] * s

        class Double(nn.Module):
            def forward(self, X):
                return 2.0 * X

            def right_inverse(self, X):
                return 0.5 * X

        tp.manual_seed(10)
        m = nn.Linear(3, 3)
        P.register_parametrization(m, "weight", RankOne())

        self.assertTrue(hasattr(m.parametrizations.weight, "original0"))
        self.assertTrue(hasattr(m.parametrizations.weight, "original1"))
        self.assertEqual(tp.linalg.matrix_rank(m.weight).item(), 1)

        with self.assertRaisesRegex(ValueError, "leave_parametrized=False"):
            P.remove_parametrizations(m, "weight", leave_parametrized=False)

        initial = m.weight.detach().clone()
        P.register_parametrization(m, "weight", Double())
        self.assertTrue(tp.allclose(m.weight, 2.0 * initial, atol=1e-6))
        self.assertEqual(len(list(m.parameters())), 3)

        P.remove_parametrizations(m, "weight", leave_parametrized=True)
        self.assertFalse(P.is_parametrized(m))
        self.assertEqual(tp.linalg.matrix_rank(m.weight).item(), 1)
        self.assertIn("weight", m._parameters)

    def test_sequence_of_length_one_registers_original0(self):
        class SequenceLen1(nn.Module):
            def forward(self, x):
                return x

            def right_inverse(self, w):
                return (w,)

        m = nn.Linear(3, 4)
        P.register_parametrization(m, "weight", SequenceLen1())

        self.assertTrue(hasattr(m.parametrizations.weight, "original0"))
        self.assertFalse(hasattr(m.parametrizations.weight, "original1"))
        self.assertEqual(tuple(m(tp.randn(2, 3)).shape), (2, 4))


class TestParametrizeValidation(unittest.TestCase):
    def test_forward_must_return_a_tensor(self):
        class NotTensor(nn.Module):
            def forward(self, X):
                return 2.0

        with self.assertRaisesRegex(ValueError, "must return a tensor"):
            P.register_parametrization(nn.Linear(4, 4), "weight", NotTensor())

    def test_forward_may_not_change_the_dtype(self):
        class ChangeDtype(nn.Module):
            def forward(self, X):
                return X.to(tp.float64)

        with self.assertRaisesRegex(ValueError, "may not change the dtype"):
            P.register_parametrization(nn.Linear(4, 4), "weight", ChangeDtype())

    def test_forward_may_not_change_the_shape(self):
        class ChangeShape(nn.Module):
            def forward(self, X):
                return X[:-1]

        with self.assertRaisesRegex(ValueError, "may not change the shape"):
            P.register_parametrization(nn.Linear(4, 4), "weight", ChangeShape())

    def test_right_inverse_may_not_change_the_dtype(self):
        class ChangeDtypeInverse(nn.Module):
            def forward(self, x):
                return x

            def right_inverse(self, w):
                return w.to(tp.float64)

        with self.assertRaisesRegex(
            ValueError, "outputs one tensor, it may not change the dtype"
        ):
            P.register_parametrization(
                nn.Linear(4, 4), "weight", ChangeDtypeInverse()
            )

    def test_right_inverse_may_not_change_the_shape(self):
        class ChangeShapeInverse(nn.Module):
            def forward(self, x):
                return x

            def right_inverse(self, w):
                return w[:-1]

        with self.assertRaisesRegex(ValueError, "may not change the shape"):
            P.register_parametrization(
                nn.Linear(4, 4), "weight", ChangeShapeInverse()
            )

    def test_unsafe_allows_a_shape_change(self):
        class ChangeShape(nn.Module):
            def forward(self, X):
                return X.reshape(-1, 1)

        m = nn.Linear(4, 4)
        P.register_parametrization(m, "weight", ChangeShape(), unsafe=True)

        self.assertTrue(P.is_parametrized(m, "weight"))
        self.assertEqual(tuple(m.weight.shape), (16, 1))


class TestParametrizationNumerics(unittest.TestCase):
    def test_symmetric_matches_manual_forward_and_gradient(self):
        np.random.seed(2)
        weight = np.random.randn(4, 4)
        inputs = np.random.randn(3, 4)

        model = nn.Linear(4, 4, dtype=tp.float64)
        with tp.no_grad():
            model.weight.copy_(tp.tensor(weight))
        P.register_parametrization(model, "weight", Symmetric())

        output = model(tp.tensor(inputs))
        output.sum().backward()

        symmetric = np.triu(weight) + np.triu(weight, 1).T
        expected_output = inputs @ symmetric.T + model.bias.detach().numpy()
        self.assertTrue(
            np.allclose(output.detach().numpy(), expected_output, atol=1e-12)
        )

        # dL/dS is the same on every column; the triu maps fold it back.
        row = inputs.sum(axis=0)
        folded = np.tile(row, (4, 1))
        expected_grad = np.where(
            np.triu(np.ones((4, 4), dtype=bool)), folded, 0.0
        ) + np.where(np.triu(np.ones((4, 4), dtype=bool), 1), folded.T, 0.0)
        self.assertTrue(
            np.allclose(
                model.parametrizations.weight.original.grad.numpy(),
                expected_grad,
                atol=1e-12,
            )
        )

    def test_weight_norm_matches_manual_formula(self):
        np.random.seed(1)
        weight = np.random.randn(3, 4)
        inputs = np.random.randn(2, 4)

        model = nn.Linear(4, 3, dtype=tp.float64)
        with tp.no_grad():
            model.weight.copy_(tp.tensor(weight))
        PZ.weight_norm(model, "weight", dim=0)
        output = model(tp.tensor(inputs))
        output.sum().backward()

        magnitude = model.parametrizations.weight.original0.detach().numpy()
        direction = model.parametrizations.weight.original1.detach().numpy()
        norm = np.linalg.norm(direction, axis=1, keepdims=True)
        normalized = magnitude * direction / norm
        expected_output = inputs @ normalized.T + model.bias.detach().numpy()
        self.assertTrue(
            np.allclose(output.detach().numpy(), expected_output, atol=1e-12)
        )

        column_sum = inputs.sum(axis=0)
        expected_g = (column_sum[None, :] * direction / norm).sum(
            axis=1, keepdims=True
        )
        expected_v = (
            magnitude * column_sum[None, :] / norm
            - magnitude * (direction @ column_sum)[:, None] * direction / norm ** 3
        )
        self.assertTrue(
            np.allclose(
                model.parametrizations.weight.original0.grad.numpy(),
                expected_g,
                atol=1e-12,
            )
        )
        self.assertTrue(
            np.allclose(
                model.parametrizations.weight.original1.grad.numpy(),
                expected_v,
                atol=1e-12,
            )
        )

    def test_weight_norm_dim_one_matches_manual_formula(self):
        np.random.seed(4)
        weight = np.random.randn(3, 4)
        inputs = np.random.randn(2, 4)

        model = nn.Linear(4, 3, dtype=tp.float64)
        with tp.no_grad():
            model.weight.copy_(tp.tensor(weight))
        PZ.weight_norm(model, "weight", dim=1)
        output = model(tp.tensor(inputs))
        output.sum().backward()

        magnitude = model.parametrizations.weight.original0.detach().numpy()
        direction = model.parametrizations.weight.original1.detach().numpy()
        normalized = magnitude * direction / np.linalg.norm(
            direction, axis=0, keepdims=True
        )
        expected_output = inputs @ normalized.T + model.bias.detach().numpy()
        self.assertTrue(
            np.allclose(output.detach().numpy(), expected_output, atol=1e-12)
        )
        self.assertIsNotNone(model.parametrizations.weight.original0.grad)
        self.assertIsNotNone(model.parametrizations.weight.original1.grad)

    def test_spectral_norm_divides_by_the_dominant_singular_value(self):
        np.random.seed(0)
        weight = np.random.randn(6, 5)

        model = nn.Linear(5, 6, dtype=tp.float64)
        with tp.no_grad():
            model.weight.copy_(tp.tensor(weight))
        PZ.spectral_norm(model, "weight", n_power_iterations=20)
        model.eval()

        sigma = np.linalg.svd(weight, compute_uv=False)[0]
        self.assertTrue(
            np.allclose(
                model.weight.detach().numpy(), weight / sigma, atol=1e-8
            )
        )

    def test_spectral_norm_normalizes_a_one_dimensional_buffer(self):
        class HasVector(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("vec", tp.randn(5))

        tp.manual_seed(2)
        module = HasVector()
        PZ.spectral_norm(module, "vec")

        self.assertLess(abs(module.vec.norm().item() - 1.0), 1e-5)

    def test_householder_initialization_matches_qr(self):
        np.random.seed(3)
        for shape in ((4, 4), (6, 4), (4, 6)):
            with self.subTest(shape=shape):
                model = nn.Linear(shape[1], shape[0], dtype=tp.float64)
                initial = model.weight.detach().numpy().copy()
                PZ.orthogonal(model, "weight", "householder")
                self.assertTrue(
                    np.allclose(
                        model.weight.detach().numpy(), _qr_q(initial), atol=1e-10
                    )
                )

    def test_all_maps_produce_orthogonal_weights(self):
        for orth_map in ("householder", "matrix_exp", "cayley"):
            for shape in ((4, 4), (6, 4), (4, 6)):
                with self.subTest(orth_map=orth_map, shape=shape):
                    model = nn.Linear(shape[1], shape[0], dtype=tp.float64)
                    PZ.orthogonal(model, "weight", orth_map)
                    weight = model.weight.detach().numpy()
                    rows, columns = weight.shape
                    if rows >= columns:
                        product = weight.T @ weight
                        expected = np.eye(columns)
                    else:
                        product = weight @ weight.T
                        expected = np.eye(rows)
                    self.assertTrue(
                        np.allclose(product, expected, atol=1e-10)
                    )

    def test_orthogonal_supports_batches_of_matrices(self):
        tp.manual_seed(4)
        model = nn.Linear(4, 6)
        model.weight = nn.Parameter(tp.randn(2, 6, 4))

        PZ.orthogonal(model, "weight", "householder")

        weight = model.weight
        self.assertEqual(tuple(weight.shape), (2, 6, 4))
        product = weight.mT @ weight
        identity = tp.eye(4).expand(2, 4, 4)
        self.assertLess(float((product - identity).abs().max()), 1e-5)

    def test_orthogonal_gradient_zeros_the_redundant_triangle(self):
        for orth_map in ("householder", "matrix_exp", "cayley"):
            for in_features, out_features in ((6, 4), (4, 6), (4, 4)):
                with self.subTest(orth_map=orth_map, shape=(out_features, in_features)):
                    model = nn.Linear(in_features, out_features)
                    PZ.orthogonal(model, "weight", orth_map)
                    model(tp.randn(3, in_features)).norm().backward()

                    grad = model.parametrizations.weight.original.grad.detach().numpy()
                    rows, columns = grad.shape
                    redundant = (
                        np.triu(grad, 1) if rows >= columns else np.tril(grad, -1)
                    )
                    self.assertTrue(np.allclose(redundant, 0.0, atol=1e-6))
                    self.assertTrue(
                        np.allclose(np.diag(grad), 0.0, atol=1e-6)
                    )

    def test_orthogonal_assignment_runs_the_right_inverse(self):
        np.random.seed(5)
        for orth_map in ("householder", "matrix_exp", "cayley"):
            for shape in ((4, 4), (6, 4), (4, 6)):
                with self.subTest(orth_map=orth_map, shape=shape):
                    model = nn.Linear(shape[1], shape[0], dtype=tp.float64)
                    PZ.orthogonal(model, "weight", orth_map)
                    target = np.random.randn(*shape)
                    model.weight = tp.tensor(target)
                    self.assertTrue(
                        np.allclose(
                            model.weight.detach().numpy(),
                            _qr_q(target),
                            atol=1e-8,
                        )
                    )

    def test_orthogonal_trivialization_is_stored_in_the_state_dict(self):
        model = nn.Linear(4, 4)
        PZ.orthogonal(model, "weight", "matrix_exp")

        self.assertIsNotNone(model.parametrizations.weight[0].base)
        self.assertIn("parametrizations.weight.0.base", model.state_dict())

    def test_no_trivialization_cannot_reinitialize_exp_or_cayley(self):
        for orth_map in ("matrix_exp", "cayley"):
            with self.subTest(orth_map=orth_map):
                model = nn.Linear(4, 4)
                PZ.orthogonal(
                    model, "weight", orth_map, use_trivialization=False
                )
                with self.assertRaisesRegex(
                    NotImplementedError, "matrix exponential or the Cayley"
                ):
                    model.weight = tp.linalg.qr(tp.randn(4, 4))[0]

    def test_orthogonal_rejects_invalid_arguments(self):
        model = nn.Linear(3, 4)
        with self.assertRaisesRegex(ValueError, "has to be one of"):
            PZ.orthogonal(model, "weight", "bogus")
        with self.assertRaisesRegex(ValueError, "Expected a matrix"):
            PZ.orthogonal(model, "bias")

        PZ.orthogonal(model, "weight")
        with self.assertRaisesRegex(ValueError, "Expected a matrix or batch"):
            model.weight = tp.randn(5, 5)


if __name__ == "__main__":
    unittest.main()
