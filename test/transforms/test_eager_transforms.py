"""Eager function transforms: gradients and Jacobians through the public API.

Analytic derivatives are written in NumPy.  Each test therefore checks the
mathematical statement of the transform rather than comparing against a second
automatic-differentiation engine.
"""

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.func as func


def _numpy(tensor):
    return tensor.detach().numpy()


def _array(values):
    return np.asarray(values, dtype=np.float64)


class TestGrad:
    def test_grad_of_a_sum_of_squares(self):
        x = tp.tensor(_array([1.0, 2.0, 3.0]))

        grad = func.grad(lambda t: (t * t).sum())(x)

        np.testing.assert_allclose(_numpy(grad), 2.0 * _array([1.0, 2.0, 3.0]))

    def test_grad_of_a_cubic(self):
        x = tp.tensor(_array([1.0, -2.0, 0.5]))

        grad = func.grad(lambda t: (t ** 3).sum())(x)

        np.testing.assert_allclose(_numpy(grad), 3.0 * _array([1.0, -2.0, 0.5]) ** 2)

    def test_grad_with_argnums_int(self):
        x = tp.tensor(_array([1.0, 2.0]))
        y = tp.tensor(_array([3.0, 4.0]))

        grad_y = func.grad(lambda a, b: (a * b).sum(), argnums=1)(x, y)

        np.testing.assert_allclose(_numpy(grad_y), _numpy(x))

    def test_grad_with_argnums_tuple(self):
        x = tp.tensor(_array([1.0, 2.0]))
        y = tp.tensor(_array([3.0, 4.0]))

        grad_x, grad_y = func.grad(
            lambda a, b: (a * b).sum(), argnums=(0, 1)
        )(x, y)

        np.testing.assert_allclose(_numpy(grad_x), _numpy(y))
        np.testing.assert_allclose(_numpy(grad_y), _numpy(x))

    def test_grad_with_has_aux(self):
        x = tp.ones(3)

        grad, aux = func.grad(
            lambda t: ((t * t).sum(), t.sum()), has_aux=True
        )(x)

        np.testing.assert_allclose(_numpy(grad), np.full(3, 2.0))
        np.testing.assert_allclose(_numpy(aux), np.full(3, 3.0))

    def test_grad_and_value(self):
        x = tp.tensor(_array([1.0, 2.0, 3.0]))

        grad, value = func.grad_and_value(lambda t: (t * t).sum())(x)

        np.testing.assert_allclose(_numpy(grad), 2.0 * _array([1.0, 2.0, 3.0]))
        assert float(value) == pytest.approx(14.0)

    def test_grad_and_value_with_has_aux(self):
        x = tp.ones(2)

        grad, (value, aux) = func.grad_and_value(
            lambda t: ((t * t).sum(), t.sum()), has_aux=True
        )(x)

        np.testing.assert_allclose(_numpy(grad), np.full(2, 2.0))
        assert float(value) == pytest.approx(2.0)
        assert float(aux) == pytest.approx(2.0)

    def test_grad_requires_a_scalar_output(self):
        with pytest.raises(RuntimeError, match="Expected f\\(\\*args\\) to return"):
            func.grad(lambda t: t * 2)(tp.ones(3))

    def test_grad_requires_a_tensor_output(self):
        with pytest.raises(RuntimeError, match="got <class 'float'>"):
            func.grad(lambda t: 3.0)(tp.ones(3))

    def test_grad_requires_tensor_inputs(self):
        with pytest.raises(ValueError, match="Expected all inputs to be Tensors"):
            func.grad(lambda t: (t * 2).sum())(np.ones(3))


class TestJvp:
    def test_jvp_of_a_square(self):
        x = tp.tensor(_array([1.0, 2.0, 3.0]))
        tangent = tp.tensor(_array([1.0, 1.0, 1.0]))

        output, directional = func.jvp(
            lambda t: t * t, (x,), (tangent,)
        )

        np.testing.assert_allclose(_numpy(output), _array([1.0, 4.0, 9.0]))
        np.testing.assert_allclose(
            _numpy(directional), 2.0 * _array([1.0, 2.0, 3.0])
        )

    def test_jvp_of_a_linear_map(self):
        matrix = _array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        x = tp.tensor(_array([0.5, -1.0]))
        tangent = tp.tensor(_array([2.0, 3.0]))

        output, directional = func.jvp(
            lambda t: t @ tp.tensor(matrix.T), (x,), (tangent,)
        )

        np.testing.assert_allclose(_numpy(output), matrix @ _array([0.5, -1.0]))
        np.testing.assert_allclose(_numpy(directional), matrix @ _array([2.0, 3.0]))

    def test_jvp_with_several_primals(self):
        x = tp.tensor(_array([1.0, 2.0]))
        y = tp.tensor(_array([3.0, 4.0]))
        vx = tp.tensor(_array([0.5, -0.5]))
        vy = tp.tensor(_array([2.0, 1.0]))

        output, directional = func.jvp(
            lambda a, b: a * b, (x, y), (vx, vy)
        )

        np.testing.assert_allclose(_numpy(output), _array([3.0, 8.0]))
        np.testing.assert_allclose(
            _numpy(directional),
            _numpy(vx) * _array([3.0, 4.0]) + _array([1.0, 2.0]) * _numpy(vy),
        )

    def test_jvp_with_has_aux(self):
        x = tp.ones(3)

        output, directional, aux = func.jvp(
            lambda t: (t * t, t.sum()), (x,), (tp.ones(3),), has_aux=True
        )

        np.testing.assert_allclose(_numpy(output), np.ones(3))
        np.testing.assert_allclose(_numpy(directional), np.full(3, 2.0))
        assert float(aux) == pytest.approx(3.0)

    def test_jvp_requires_matching_tangent_shapes(self):
        with pytest.raises(RuntimeError, match="tangent at flattened index"):
            func.jvp(lambda t: t * t, (tp.ones(3),), (tp.ones(4),))

    def test_jvp_rejects_non_tensor_outputs(self):
        with pytest.raises(RuntimeError, match="expected f\\(\\*primals\\)"):
            func.jvp(lambda t: 3.0, (tp.ones(3),), (tp.ones(3),), strict=True)


class TestVjp:
    def test_vjp_returns_output_and_pullback(self):
        x = tp.tensor(_array([1.0, 2.0, 3.0]))

        output, pullback = func.vjp(lambda t: t * t, x)
        (grad,) = pullback(tp.ones(3))

        np.testing.assert_allclose(_numpy(output), _array([1.0, 4.0, 9.0]))
        np.testing.assert_allclose(
            _numpy(grad), 2.0 * _array([1.0, 2.0, 3.0])
        )

    def test_vjp_with_a_weighted_cotangent(self):
        x = tp.tensor(_array([1.0, 2.0]))
        cotangent = tp.tensor(_array([2.0, 5.0]))

        _, pullback = func.vjp(lambda t: t * t, x)
        (grad,) = pullback(cotangent)

        np.testing.assert_allclose(
            _numpy(grad), _numpy(cotangent) * 2.0 * _array([1.0, 2.0])
        )

    def test_vjp_returns_one_gradient_per_primal(self):
        x = tp.tensor(_array([1.0, 2.0]))
        y = tp.tensor(_array([3.0, 4.0]))

        _, pullback = func.vjp(lambda a, b: a * b, x, y)
        grad_x, grad_y = pullback(tp.ones(2))

        np.testing.assert_allclose(_numpy(grad_x), _numpy(y))
        np.testing.assert_allclose(_numpy(grad_y), _numpy(x))

    def test_vjp_with_several_outputs(self):
        x = tp.tensor(_array([1.0, 2.0]))

        _, pullback = func.vjp(lambda t: (t * 2, t * 3), x)
        (grad,) = pullback((tp.ones(2), tp.ones(2)))

        np.testing.assert_allclose(_numpy(grad), np.full(2, 5.0))

    def test_vjp_cotangent_structure_must_match(self):
        _, pullback = func.vjp(lambda t: (t * 2, t * 3), tp.ones(2))

        with pytest.raises(RuntimeError, match="pytree structure"):
            pullback(tp.ones(2))

    def test_vjp_with_pytree_output(self):
        x = tp.tensor(_array([1.0, 2.0]))

        _, pullback = func.vjp(lambda t: {"a": t * 2}, x)
        (grad,) = pullback({"a": tp.ones(2)})

        np.testing.assert_allclose(_numpy(grad), np.full(2, 2.0))

    def test_vjp_with_has_aux(self):
        x = tp.tensor(_array([1.0, 2.0]))

        output, pullback, aux = func.vjp(
            lambda t: (t * t, t.sum()), x, has_aux=True
        )
        (grad,) = pullback(tp.ones(2))

        np.testing.assert_allclose(_numpy(output), _array([1.0, 4.0]))
        np.testing.assert_allclose(
            _numpy(grad), 2.0 * _array([1.0, 2.0])
        )
        assert float(aux) == pytest.approx(3.0)


class TestJacobians:
    def test_jacrev_of_an_elementwise_map(self):
        x = tp.tensor(_array([1.0, 2.0, 3.0]))

        jacobian = func.jacrev(lambda t: t * t)(x)

        np.testing.assert_allclose(_numpy(jacobian), np.diag(2.0 * _array([1.0, 2.0, 3.0])))

    def test_jacfwd_agrees_with_jacrev(self):
        x = tp.tensor(_array([0.5, 1.0, 2.0]))

        reverse = func.jacrev(lambda t: t ** 3)(x)
        forward = func.jacfwd(lambda t: t ** 3)(x)

        np.testing.assert_allclose(_numpy(reverse), _numpy(forward))

    def test_jacrev_of_a_coupled_map(self):
        x = tp.tensor(_array([2.0, 3.0]))

        jacobian = func.jacrev(lambda t: tp.stack([t[0] * t[1], t[1] * t[1]]))(x)

        np.testing.assert_allclose(
            _numpy(jacobian), _array([[3.0, 2.0], [0.0, 6.0]])
        )

    def test_jacfwd_of_a_coupled_map(self):
        x = tp.tensor(_array([2.0, 3.0]))

        jacobian = func.jacfwd(lambda t: tp.stack([t[0] * t[1], t[0] * t[0]]))(x)

        np.testing.assert_allclose(
            _numpy(jacobian), _array([[3.0, 2.0], [4.0, 0.0]])
        )

    def test_jacrev_with_argnums_tuple(self):
        x = tp.tensor(_array([1.0, 2.0]))
        y = tp.tensor(_array([3.0, 4.0]))

        jac_x, jac_y = func.jacrev(
            lambda a, b: a * b, argnums=(0, 1)
        )(x, y)

        np.testing.assert_allclose(_numpy(jac_x), np.diag(_numpy(y)))
        np.testing.assert_allclose(_numpy(jac_y), np.diag(_numpy(x)))

    def test_jacrev_chunk_size_does_not_change_the_result(self):
        x = tp.tensor(_array([1.0, 2.0, 3.0]))

        plain = func.jacrev(lambda t: t * t)(x)
        chunked = func.jacrev(lambda t: t * t, chunk_size=1)(x)

        np.testing.assert_allclose(_numpy(plain), _numpy(chunked))

    def test_jacrev_with_has_aux(self):
        x = tp.tensor(_array([1.0, 2.0]))

        jacobian, (aux_value, aux_vector) = func.jacrev(
            lambda t: (t * t, (t.sum(), t * 2)), has_aux=True
        )(x)

        np.testing.assert_allclose(_numpy(jacobian), np.diag(_array([2.0, 4.0])))
        assert float(aux_value) == pytest.approx(3.0)
        np.testing.assert_allclose(_numpy(aux_vector), _array([2.0, 4.0]))

    def test_jacrev_of_a_scalar_output_is_the_gradient(self):
        x = tp.tensor(_array([1.0, 2.0, 3.0]))

        grad = func.jacrev(lambda t: (t * t).sum())(x)

        np.testing.assert_allclose(_numpy(grad), 2.0 * _array([1.0, 2.0, 3.0]))

    def test_jacrev_rejects_non_tensor_outputs(self):
        with pytest.raises(RuntimeError, match="expected f\\(\\*primals\\)"):
            func.jacrev(lambda t: 3.0)(tp.ones(2))


class TestHessian:
    def test_hessian_of_a_cubic_is_diagonal(self):
        x = tp.tensor(_array([1.0, 2.0, 3.0]))

        hessian = func.hessian(lambda t: (t ** 3).sum())(x)

        np.testing.assert_allclose(
            _numpy(hessian), np.diag(6.0 * _array([1.0, 2.0, 3.0]))
        )

    def test_hessian_has_off_diagonal_terms(self):
        x = tp.tensor(_array([2.0, 3.0]))

        hessian = func.hessian(lambda t: t[0] * t[1] * t[1])(x)

        np.testing.assert_allclose(
            _numpy(hessian), _array([[0.0, 6.0], [6.0, 4.0]])
        )

    def test_hessian_is_symmetric(self):
        x = tp.tensor(_array([0.5, -1.5, 2.0]))

        hessian = _numpy(
            func.hessian(lambda t: (t * t * t).sum() + t[0] * t[2])(x)
        )

        np.testing.assert_allclose(hessian, hessian.T)

    def test_hessian_with_argnums_tuple(self):
        x = tp.tensor(_array([1.0, 2.0]))
        y = tp.tensor(_array([3.0, 4.0]))

        (h_xx, h_xy), (h_yx, h_yy) = func.hessian(
            lambda a, b: (a * b).sum(), argnums=(0, 1)
        )(x, y)

        np.testing.assert_allclose(_numpy(h_xx), np.zeros((2, 2)))
        np.testing.assert_allclose(_numpy(h_xy), np.eye(2))
        np.testing.assert_allclose(_numpy(h_yx), np.eye(2))
        np.testing.assert_allclose(_numpy(h_yy), np.zeros((2, 2)))

    def test_hessian_matches_jacrev_of_grad(self):
        x = tp.tensor(_array([1.0, 2.0, 3.0]))

        direct = func.hessian(lambda t: (t ** 3).sum())(x)
        composed = func.jacrev(func.grad(lambda t: (t ** 3).sum()))(x)

        np.testing.assert_allclose(_numpy(direct), _numpy(composed))


class TestLinearize:
    def test_linearize_returns_the_value_and_a_jvp(self):
        x = tp.tensor(_array([1.0, 2.0]))

        value, jvp_fn = func.linearize(lambda t: t * t, x)

        np.testing.assert_allclose(_numpy(value), _array([1.0, 4.0]))
        np.testing.assert_allclose(_numpy(jvp_fn(tp.ones(2))), _array([2.0, 4.0]))

    def test_linearize_matches_jvp(self):
        x = tp.tensor(_array([0.5, -1.0]))
        tangent = tp.tensor(_array([2.0, 3.0]))

        _, jvp_fn = func.linearize(lambda t: t ** 3, x)
        expected = func.jvp(lambda t: t ** 3, (x,), (tangent,))[1]

        np.testing.assert_allclose(_numpy(jvp_fn(tangent)), _numpy(expected))

    def test_linearize_with_several_primals(self):
        x = tp.ones(2)
        y = tp.ones(2) * 2.0

        value, jvp_fn = func.linearize(lambda a, b: a * b, x, y)

        np.testing.assert_allclose(_numpy(value), np.full(2, 2.0))
        directional = jvp_fn(tp.zeros(2), tp.ones(2))
        np.testing.assert_allclose(_numpy(directional), np.full(2, 1.0))


class TestFunctionalize:
    def test_functionalize_rewrites_an_in_place_update(self):
        original = tp.ones(3)

        out = func.functionalize(lambda t: t.add_(1))(original)

        np.testing.assert_allclose(_numpy(out), np.full(3, 2.0))
        np.testing.assert_allclose(_numpy(original), np.full(3, 1.0))

    def test_functionalize_accepts_a_pure_function(self):
        out = func.functionalize(lambda t: t + 1)(tp.ones(2))
        np.testing.assert_allclose(_numpy(out), np.full(2, 2.0))

    def test_functionalize_can_remove_views(self):
        out = func.functionalize(
            lambda t: t.view(-1), remove="mutations_and_views"
        )(tp.ones(2, 2))
        np.testing.assert_allclose(_numpy(out), np.ones(4))

    def test_functionalize_validates_the_remove_argument(self):
        with pytest.raises(RuntimeError, match="remove must be one of"):
            func.functionalize(lambda t: t, remove="bogus")


class TestFunctionalCall:
    def test_functional_call_uses_the_supplied_parameters(self):
        module = tp.nn.Linear(2, 2)
        params = dict(module.named_parameters())
        replaced = {
            "weight": tp.zeros(2, 2),
            "bias": tp.tensor(_array([1.0, -1.0]), dtype=tp.float32),
        }

        out = func.functional_call(module, replaced, (tp.ones(1, 2),))

        np.testing.assert_allclose(_numpy(out), _array([[1.0, -1.0]]))

    def test_functional_call_does_not_touch_the_module(self):
        module = tp.nn.Linear(2, 2)
        before = _numpy(module.weight).copy()

        func.functional_call(
            module, {"weight": tp.zeros(2, 2), "bias": tp.zeros(2)},
            (tp.ones(1, 2),),
        )

        np.testing.assert_allclose(_numpy(module.weight), before)

    def test_functional_call_defaults_to_the_module_parameters(self):
        module = tp.nn.Linear(2, 2)
        out = func.functional_call(module, {}, (tp.ones(1, 2),))
        expected = module(tp.ones(1, 2))
        np.testing.assert_allclose(_numpy(out), _numpy(expected))

    def test_functional_call_strict_rejects_missing_keys(self):
        module = tp.nn.Linear(2, 2)

        with pytest.raises(RuntimeError, match="Missing key"):
            func.functional_call(
                module, {"weight": tp.zeros(2, 2)}, (tp.ones(1, 2),),
                strict=True,
            )

    def test_functional_call_works_on_a_nested_module(self):
        class Nested(tp.nn.Module):
            def __init__(self):
                super().__init__()
                self.first = tp.nn.Linear(2, 2)
                self.second = tp.nn.Linear(2, 2)

            def forward(self, x):
                return self.second(self.first(x))

        module = Nested()
        params = dict(module.named_parameters())
        params = {name: tp.zeros_like(value) for name, value in params.items()}

        out = func.functional_call(module, params, (tp.ones(1, 2),))

        np.testing.assert_allclose(_numpy(out), np.zeros((1, 2)))

    def test_gradients_flow_through_functional_call(self):
        module = tp.nn.Linear(2, 2)
        params = dict(module.named_parameters())
        weight = tp.ones(2, 2)

        def loss(w):
            out = func.functional_call(
                module, {"weight": w, "bias": tp.zeros(2)}, (tp.ones(1, 2),)
            )
            return (out * out).sum()

        grad = func.grad(loss)(weight)

        # Every output is the row sum of the weight, so d(out_j^2)/dw = 2*out_j.
        np.testing.assert_allclose(_numpy(grad), np.full((2, 2), 4.0))


class TestStackModuleState:
    def test_stack_module_state_shapes(self):
        modules = [tp.nn.Linear(3, 2) for _ in range(4)]

        params, buffers = func.stack_module_state(modules)

        assert buffers == {}
        assert tuple(params["weight"].shape) == (4, 2, 3)
        assert tuple(params["bias"].shape) == (4, 2)

    def test_stacked_state_calls_each_model(self):
        modules = [tp.nn.Linear(2, 2) for _ in range(3)]
        params, _ = func.stack_module_state(modules)
        template = tp.nn.Linear(2, 2)
        x = tp.ones(1, 2)

        outputs = func.vmap(
            lambda state: func.functional_call(template, state, (x,))
        )(params)

        np.testing.assert_allclose(
            _numpy(outputs), np.stack([_numpy(m(x)) for m in modules])
        )

    def test_stack_module_state_rejects_mismatched_shapes(self):
        with pytest.raises(RuntimeError, match="equal size"):
            func.stack_module_state([tp.nn.Linear(2, 3), tp.nn.Linear(3, 3)])


class TestComposition:
    def test_vmap_of_grad(self):
        x = tp.tensor(_array([[1.0, 2.0], [3.0, 4.0]]))

        grads = func.vmap(func.grad(lambda row: (row * row).sum()))(x)

        np.testing.assert_allclose(_numpy(grads), 2.0 * _array([[1.0, 2.0], [3.0, 4.0]]))

    def test_jacrev_of_a_vmapped_function(self):
        x = tp.tensor(_array([1.0, 2.0]))

        jacobian = func.jacrev(func.vmap(lambda value: value * value))(x)

        np.testing.assert_allclose(_numpy(jacobian), np.diag(_array([2.0, 4.0])))

    def test_grad_of_jacrev_gives_the_hessian(self):
        x = tp.tensor(_array([1.0, 2.0]))

        composed = func.jacrev(func.grad(lambda t: (t ** 3).sum()))(x)
        direct = func.hessian(lambda t: (t ** 3).sum())(x)

        np.testing.assert_allclose(_numpy(composed), _numpy(direct))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
