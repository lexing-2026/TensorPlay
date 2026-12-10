from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Iterable
from typing import Any

from ...tensor_type import Dyn, TensorType
from .constraint import (
    ApplyBroadcasting,
    BinConstraintD,
    BinConstraintT,
    BVar,
    CalcConv,
    CalcMaxPool,
    CalcProduct,
    CanReshape,
    Conj,
    Constraint,
    DGreatestUpperBound,
    Disj,
    DVar,
    F,
    GetItem,
    GetItemTensor,
    IndexSelect,
    Prod,
    T,
    TGreatestUpperBound,
    TVar,
    Transpose,
    is_algebraic_expression,
    is_bool_expr,
    is_dim,
)
from .operation import (
    op_add,
    op_consistency,
    op_div,
    op_eq,
    op_gt,
    op_leq,
    op_lt,
    op_matching,
    op_mod,
    op_mul,
    op_neq,
    op_precision,
    op_sub,
)
from .constraint_generator import MAX_TENSOR_RANK
from .util import gen_dvar, gen_nat_constraints, gen_tensor_dims

__all__ = [
    "apply_padding",
    "broadcast_dim",
    "calc_last_two_dims",
    "create_equality_constraints_for_broadcasting",
    "gen_all_reshape_possibilities",
    "gen_broadcasting_constraints",
    "gen_consistency_constraints",
    "gen_greatest_upper_bound",
    "gen_lists_of_dims",
    "generate_all_broadcasting_possibilities_no_padding",
    "generate_all_int_dyn_dim_possibilities",
    "generate_binconstraint_d",
    "generate_binconstraint_t",
    "generate_broadcasting",
    "generate_calc_conv",
    "generate_calc_maxpool",
    "generate_calc_product",
    "generate_conj",
    "generate_d_gub",
    "generate_disj",
    "generate_gub",
    "generate_reshape",
    "is_dim_div_by_target",
    "is_target_div_by_dim",
    "no_broadcast_dim_with_index",
    "register_transformation_rule",
    "transform_constraint",
    "transform_get_item",
    "transform_get_item_tensor",
    "transform_index_select",
    "transform_transpose",
    "valid_index",
    "valid_index_tensor",
]

_RULES: dict[type[Constraint], Callable[[Constraint, int], tuple[Constraint, int]]] = {}


def register_transformation_rule(kind: type[Constraint]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        _RULES[kind] = function
        return function

    return decorate


def valid_index(index: int, dims: list[DVar]) -> Constraint:
    return T() if -len(dims) <= index < len(dims) else F()


def valid_index_tensor(index: tuple[Any, ...], dims: list[DVar]) -> Constraint:
    consumed = sum(item is not None and not isinstance(item, int) or isinstance(item, int) for item in index)
    return T() if consumed <= len(dims) else F()


@register_transformation_rule(Transpose)
def transform_transpose(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    assert isinstance(constraint, Transpose)
    dimensions, counter = gen_tensor_dims(constraint.tensor_size, counter)
    result = list(dimensions)
    first = constraint.index1 % len(result)
    second = constraint.index2 % len(result)
    result[first], result[second] = result[second], result[first]
    return Conj([
        BinConstraintT(constraint.input_var, TensorType(dimensions), op_eq),
        BinConstraintT(constraint.output, TensorType(result), op_eq),
        *gen_nat_constraints(dimensions),
    ]), counter


@register_transformation_rule(IndexSelect)
def transform_index_select(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    assert isinstance(constraint, IndexSelect)
    dimensions, counter = gen_tensor_dims(constraint.tensor_size, counter)
    result = list(dimensions)
    if -len(result) <= constraint.index < len(result):
        result[constraint.index % len(result)] = constraint.dim_replace
    else:
        return F(), counter
    return Conj([
        BinConstraintT(constraint.input_var, TensorType(dimensions), op_eq),
        BinConstraintT(constraint.output, TensorType(result), op_eq),
        *gen_nat_constraints(dimensions),
    ]), counter


@register_transformation_rule(GetItem)
def transform_get_item(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    assert isinstance(constraint, GetItem)
    dimensions, counter = gen_tensor_dims(constraint.tensor_size, counter)
    if not -len(dimensions) <= constraint.index < len(dimensions):
        return F(), counter
    return Conj([
        BinConstraintT(constraint.input_var, TensorType(dimensions), op_eq),
        BinConstraintD(constraint.res, dimensions[constraint.index % len(dimensions)], op_eq),
        *gen_nat_constraints(dimensions),
    ]), counter


@register_transformation_rule(GetItemTensor)
def transform_get_item_tensor(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    assert isinstance(constraint, GetItemTensor)
    dimensions, counter = gen_tensor_dims(constraint.tensor_size, counter)
    output: list[Any] = []
    consumed = 0
    for item in constraint.index_tuple:
        if item is None:
            output.append(1)
        elif isinstance(item, slice):
            if consumed >= len(dimensions):
                return F(), counter
            output.append(dimensions[consumed])
            consumed += 1
        else:
            if consumed >= len(dimensions):
                return F(), counter
            consumed += 1
    output.extend(dimensions[consumed:])
    if len(output) > 4:
        return F(), counter
    return Conj([
        BinConstraintT(constraint.input_var, TensorType(dimensions), op_eq),
        BinConstraintT(constraint.res, TensorType(output), op_eq),
        *gen_nat_constraints(dimensions),
    ]), counter


@register_transformation_rule(BinConstraintT)
def generate_binconstraint_t(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    """Rewrite tensor-level relations into equalities on types and dimensions."""

    assert isinstance(constraint, BinConstraintT)

    if constraint.op == op_precision:
        if constraint.lhs == Dyn:
            return T(), counter
        if isinstance(constraint.lhs, TensorType):
            if all(dimension != Dyn for dimension in constraint.lhs.dims):
                return BinConstraintT(constraint.lhs, constraint.rhs, op_eq), counter
            fresh: list[DVar] = []
            for _ in constraint.lhs.dims:
                dimension, counter = gen_dvar(counter)
                fresh.append(dimension)
            return (
                Conj(
                    [
                        *[
                            BinConstraintD(old, new, op_precision)
                            for new, old in zip(fresh, constraint.lhs.dims)
                        ],
                        BinConstraintT(constraint.rhs, TensorType(fresh), op_eq),
                        *[BinConstraintD(1, new, op_leq) for new in fresh],
                    ]
                ),
                counter,
            )
        return constraint, counter

    if constraint.op == op_matching:
        if not isinstance(constraint.rhs, TensorType):
            raise AssertionError(f"expected a tensor type, got {constraint.rhs!r}")
        dims = list(constraint.rhs.dims)
        all_dynamic = Conj(
            [
                BinConstraintT(constraint.lhs, Dyn, op_eq),
                *[BinConstraintD(dimension, Dyn, op_eq) for dimension in dims],
            ]
        )
        return (
            Disj([all_dynamic, BinConstraintT(constraint.lhs, constraint.rhs, op_eq)]),
            counter,
        )

    if constraint.op == op_consistency:
        dynamic_either = Disj(
            [
                BinConstraintT(constraint.lhs, Dyn, op_eq),
                BinConstraintT(constraint.rhs, Dyn, op_eq),
            ]
        )
        per_rank, counter = gen_consistency_constraints(constraint, counter)
        return Disj([dynamic_either, *per_rank]), counter

    if constraint.op == op_leq:
        if not isinstance(constraint.rhs, int):
            raise AssertionError(f"rank bound must be an integer, got {constraint.rhs!r}")
        options: list[Constraint] = [BinConstraintT(constraint.lhs, Dyn, op_eq)]
        for rank in range(1, constraint.rhs + 1):
            dims: list[DVar] = []
            for _ in range(rank):
                dimension, counter = gen_dvar(counter)
                dims.append(dimension)
            options.append(BinConstraintT(constraint.lhs, TensorType(dims), op_eq))
        return Disj(options), counter

    return constraint, counter


@register_transformation_rule(BinConstraintD)
def generate_binconstraint_d(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    assert isinstance(constraint, BinConstraintD)
    if constraint.op == op_precision:
        if isinstance(constraint.lhs, int):
            return BinConstraintD(constraint.lhs, constraint.rhs, op_eq), counter
        if constraint.lhs == Dyn:
            return T(), counter
        return constraint, counter
    if constraint.op == op_consistency:
        # Consistent dimensions are either equal or interchangeable with an
        # unknown size.
        return Disj([
            BinConstraintD(constraint.lhs, constraint.rhs, op_eq),
            BinConstraintD(constraint.rhs, Dyn, op_eq),
            BinConstraintD(constraint.lhs, Dyn, op_eq),
        ]), counter
    return constraint, counter


@register_transformation_rule(Conj)
def generate_conj(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    assert isinstance(constraint, Conj)
    values: list[Constraint] = []
    for item in constraint.conjucts:
        transformed, counter = transform_constraint(item, counter)
        if isinstance(transformed, F):
            return F(), counter
        if not isinstance(transformed, T):
            values.append(transformed)
    return Conj(values), counter


@register_transformation_rule(Disj)
def generate_disj(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    assert isinstance(constraint, Disj)
    values: list[Constraint] = []
    for item in constraint.disjuncts:
        transformed, counter = transform_constraint(item, counter)
        if isinstance(transformed, T):
            return T(), counter
        if not isinstance(transformed, F):
            values.append(transformed)
    return Disj(values), counter


@register_transformation_rule(TGreatestUpperBound)
def generate_gub(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    """The bound is unknown as soon as one side is, or equal to either side."""

    assert isinstance(constraint, TGreatestUpperBound)
    either_dynamic = Conj([
        Disj([
            BinConstraintT(constraint.rhs1, Dyn, op_eq),
            BinConstraintT(constraint.rhs2, Dyn, op_eq),
        ]),
        BinConstraintT(constraint.res, Dyn, op_eq),
    ])
    per_rank, counter = gen_greatest_upper_bound(constraint, counter)
    return Disj([either_dynamic, *per_rank]), counter


@register_transformation_rule(DGreatestUpperBound)
def generate_d_gub(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    """The bound of two dimensions is known once one of them is."""

    assert isinstance(constraint, DGreatestUpperBound)
    left_unknown = Conj([
        BinConstraintD(constraint.rhs1, Dyn, op_eq),
        BinConstraintD(constraint.res, constraint.rhs2, op_eq),
    ])
    right_unknown = Conj([
        BinConstraintD(constraint.rhs2, Dyn, op_eq),
        BinConstraintD(constraint.res, constraint.rhs1, op_eq),
    ])
    both_known = Conj([
        BinConstraintD(constraint.rhs2, constraint.rhs1, op_eq),
        BinConstraintD(constraint.res, constraint.rhs1, op_eq),
    ])
    return Disj([left_unknown, right_unknown, both_known]), counter


@register_transformation_rule(CalcConv)
def generate_calc_conv(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    if not isinstance(constraint, CalcConv):
        raise TypeError(type(constraint))
    dimensions, counter = gen_tensor_dims(4, counter)
    result_type = TensorType(dimensions)
    result_constraint = BinConstraintT(constraint.conv_result, result_type, op_eq)
    channel_constraint = Conj([
        BinConstraintD(dimensions[1], constraint.c_out, op_eq),
        BinConstraintD(dimensions[1], Dyn, op_neq),
    ])
    batch_constraint = BinConstraintD(
        constraint.matching_constraint[0], dimensions[0], op_eq
    )
    height_constraint, width_constraint = calc_last_two_dims(constraint, dimensions)
    natural_constraints = Conj([
        BinConstraintD(0, dimension, op_leq) for dimension in dimensions
    ])
    return Conj([
        result_constraint,
        channel_constraint,
        batch_constraint,
        height_constraint,
        width_constraint,
        natural_constraints,
    ]), counter


@register_transformation_rule(CalcMaxPool)
def generate_calc_maxpool(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    if not isinstance(constraint, CalcMaxPool):
        raise TypeError(type(constraint))
    dimensions, counter = gen_tensor_dims(4, counter)
    result_type = TensorType(dimensions)
    result_constraint = BinConstraintT(constraint.maxpool_result, result_type, op_eq)
    channel_constraint = BinConstraintD(
        constraint.matching_constraint[1], dimensions[1], op_eq
    )
    batch_constraint = BinConstraintD(
        constraint.matching_constraint[0], dimensions[0], op_eq
    )
    height_constraint, width_constraint = calc_last_two_dims(constraint, dimensions)
    natural_constraints = Conj([
        BinConstraintD(0, dimension, op_leq) for dimension in dimensions
    ])
    return Conj([
        result_constraint,
        channel_constraint,
        batch_constraint,
        height_constraint,
        width_constraint,
        natural_constraints,
    ]), counter


@register_transformation_rule(CalcProduct)
def generate_calc_product(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    """Flattening keeps the dimensions outside ``[start, end)`` unchanged.

    The merged slot is a fresh dimension equal to the product of the merged
    dimensions when they are all known, and unknown as soon as one of them is.
    """

    assert isinstance(constraint, CalcProduct)
    dims = list(constraint.dims_to_flatten)
    start, end = constraint.start, constraint.end
    flattened = constraint.flattened
    rank = len(dims)

    boundary = T() if 0 <= start and start < end and end <= rank else F()

    before = dims[:start]
    after = dims[end:]
    merged = dims[start:end]

    branches: list[Constraint] = []
    for possibility in generate_all_int_dyn_dim_possibilities(merged):
        possibility = list(possibility)
        contains_unknown = not all(item.op == op_neq for item in possibility)

        if contains_unknown:
            target_dims = before + [Dyn] + after
            if len(target_dims) > MAX_TENSOR_RANK:
                branches.append(F())
            else:
                branches.append(
                    Conj([BinConstraintT(flattened, TensorType(target_dims), op_eq), *possibility])
                )
        else:
            product, counter = gen_dvar(counter)
            target_dims = before + [product] + after
            if len(target_dims) > MAX_TENSOR_RANK:
                branches.append(F())
            else:
                branches.append(
                    Conj([
                        BinConstraintT(flattened, TensorType(target_dims), op_eq),
                        BinConstraintD(product, Prod(merged), op_eq),
                        BinConstraintD(product, Dyn, op_neq),
                        *possibility,
                    ])
                )

    return Conj([Disj(branches), boundary]), counter


@register_transformation_rule(CanReshape)
def generate_reshape(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    """A reshape is possible when the products agree in every consistent case.

    Each rank of the source and each combination of known/unknown source
    dimensions becomes one branch, so an unknown source stays flexible while a
    fully known one must multiply out to the target.
    """

    assert isinstance(constraint, CanReshape)
    dims, counter = gen_tensor_dims(MAX_TENSOR_RANK, counter)
    d1, d2, d3, d4 = dims
    target = list(constraint.target.dims)

    dynamic_source = BinConstraintT(constraint.src, Dyn, op_eq)
    by_rank = [
        BinConstraintT(constraint.src, TensorType(list(dims[:rank])), op_eq)
        for rank in range(1, MAX_TENSOR_RANK + 1)
    ]
    is_dynamic = [BinConstraintD(dimension, Dyn, op_eq) for dimension in dims]
    is_known = [BinConstraintD(dimension, Dyn, op_neq) for dimension in dims]
    naturals = [BinConstraintD(0, dimension, op_leq) for dimension in dims]

    if all(dimension != Dyn for dimension in target):
        branches: list[Constraint] = [
            Conj([by_rank[0], Disj([
                is_dynamic[0],
                Conj([is_known[0], BinConstraintD(d1, Prod(target), op_eq)]),
            ])])
        ]
        for rank in range(2, MAX_TENSOR_RANK + 1):
            branches.append(
                Conj([
                    by_rank[rank - 1],
                    gen_all_reshape_possibilities(list(dims[:rank]), target),
                ])
            )
        return Conj([Disj([dynamic_source, *branches]), *naturals]), counter

    known_target = [dimension for dimension in target if dimension != Dyn]
    branches = [
        Conj([by_rank[0], Disj([
            is_dynamic[0],
            Conj([is_known[0], is_dim_div_by_target(known_target, d1)]),
        ])])
    ]
    for rank in range(2, MAX_TENSOR_RANK + 1):
        all_known = Conj([
            *is_known[:rank],
            is_dim_div_by_target(known_target, Prod(list(dims[:rank]))),
        ])
        branches.append(
            Conj([by_rank[rank - 1], Disj([Disj(is_dynamic[:rank]), all_known])])
        )
    return Conj([Disj([dynamic_source, *branches]), *naturals]), counter


@register_transformation_rule(ApplyBroadcasting)
def generate_broadcasting(constraint: Constraint, counter: int) -> tuple[Constraint, int]:
    """Broadcasting is possible rank by rank, with or without padding."""

    assert isinstance(constraint, ApplyBroadcasting)
    result1, result2 = constraint.res1, constraint.res2
    input1, input2 = constraint.input1, constraint.input2

    input1_dynamic = BinConstraintT(input1, Dyn, op_eq)
    input2_dynamic = BinConstraintT(input2, Dyn, op_eq)
    result1_equals_input1 = BinConstraintT(input1, result1, op_eq)
    result2_equals_input2 = BinConstraintT(input2, result2, op_eq)

    first_dynamic = Conj(
        [input1_dynamic, result1_equals_input1, result2_equals_input2]
    )
    second_dynamic = Conj(
        [input2_dynamic, result1_equals_input1, result2_equals_input2]
    )

    options: list[Constraint] = [first_dynamic, second_dynamic]
    naturals: list[Constraint] = []
    for rank in range(1, MAX_TENSOR_RANK + 1):
        without_padding, padded_first, padded_second, rank_naturals, counter = (
            gen_broadcasting_constraints(input1, input2, result1, result2, rank, counter)
        )
        options.extend([without_padding, padded_first, padded_second])
        naturals.extend(rank_naturals)

    return Conj([Disj(options), *naturals]), counter


def transform_constraint(constraint: Constraint, counter: int = 0) -> tuple[Constraint, int]:
    if isinstance(constraint, (T, F)):
        return constraint, counter
    rule = _RULES.get(type(constraint))
    if rule is None:
        raise NotImplementedError(f"no transformation rule for {type(constraint).__name__}")
    return rule(constraint, counter)


def _pair(value: Any) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    values = tuple(value)
    if len(values) != 2:
        raise ValueError("spatial parameters require one or two values")
    return int(values[0]), int(values[1])


def calc_last_two_dims(
    constraint: CalcConv | CalcMaxPool, dimensions: list[DVar]
) -> tuple[Constraint, Constraint]:
    if not isinstance(constraint, (CalcConv, CalcMaxPool)):
        raise AssertionError(
            f"expected convolution or pooling constraint, got {type(constraint)}"
        )
    if len(dimensions) < 4 or len(constraint.matching_constraint) < 4:
        raise ValueError("spatial shape constraints require four dimensions")

    input_height, input_width = constraint.matching_constraint[2:4]
    output_height, output_width = dimensions[2:4]
    padding = _pair(constraint.padding)
    kernel = _pair(constraint.kernel)
    stride = _pair(constraint.stride)
    dilation = _pair(constraint.dilation)

    height_dynamic = Conj([
        BinConstraintD(output_height, Dyn, op_eq),
        BinConstraintD(input_height, Dyn, op_eq),
    ])
    width_dynamic = Conj([
        BinConstraintD(output_width, Dyn, op_eq),
        BinConstraintD(input_width, Dyn, op_eq),
    ])
    height_static = Conj([
        BinConstraintD(output_height, Dyn, op_neq),
        BinConstraintD(input_height, Dyn, op_neq),
    ])
    width_static = Conj([
        BinConstraintD(output_width, Dyn, op_neq),
        BinConstraintD(input_width, Dyn, op_neq),
    ])

    height_numerator = BinConstraintD(
        BinConstraintD(
            BinConstraintD(input_height, BinConstraintD(2, padding[0], op_mul), op_add),
            BinConstraintD(
                dilation[0], BinConstraintD(kernel[0], 1, op_sub), op_mul
            ),
            op_sub,
        ),
        1,
        op_sub,
    )
    height_formula = BinConstraintD(
        BinConstraintD(height_numerator, stride[0], op_div), 1, op_add
    )
    width_numerator = BinConstraintD(
        BinConstraintD(
            BinConstraintD(input_width, BinConstraintD(2, padding[1], op_mul), op_add),
            BinConstraintD(
                dilation[1], BinConstraintD(kernel[1], 1, op_sub), op_mul
            ),
            op_sub,
        ),
        1,
        op_sub,
    )
    width_formula = BinConstraintD(
        BinConstraintD(width_numerator, stride[1], op_div), 1, op_add
    )
    return (
        Disj([
            height_dynamic,
            Conj([height_static, BinConstraintD(output_height, height_formula, op_eq)]),
        ]),
        Disj([
            width_dynamic,
            Conj([width_static, BinConstraintD(output_width, width_formula, op_eq)]),
        ]),
    )


def generate_all_int_dyn_dim_possibilities(dimensions: list[Any]) -> list[tuple[Any, ...]]:
    """Every combination of a dimension being unknown or a concrete size."""

    dynamic = [BinConstraintD(dimension, Dyn, op_eq) for dimension in dimensions]
    known = [BinConstraintD(dimension, Dyn, op_neq) for dimension in dimensions]
    per_dimension = [list(pair) for pair in zip(dynamic, known)]
    return list(itertools.product(*per_dimension))


def is_target_div_by_dim(target: list[Any], dimension: Any) -> Constraint:
    """The target product is divisible by the given input dimension."""

    return BinConstraintD(
        BinConstraintD(Prod(target), dimension, op_mod), 0, op_eq
    )


def is_dim_div_by_target(dimension: Any, target: list[Any]) -> Constraint:
    """The given input dimension is divisible by the target product."""

    return BinConstraintD(
        BinConstraintD(dimension, Prod(target), op_mod), 0, op_eq
    )


def gen_all_reshape_possibilities(
    dimensions: list[DVar], target: list[Any]
) -> Constraint:
    """Reshape branches for one input rank and one fully known target.

    When every input dimension is known the products must be equal; when some
    are unknown the known ones only need to divide the target product.
    """

    constraints: list[Constraint] = []
    for possibility in generate_all_int_dyn_dim_possibilities(dimensions):
        known_dimensions = [
            item.lhs for item in possibility if item.op == op_neq
        ]
        if not known_dimensions:
            constraints.append(Conj(list(possibility)))
        elif len(known_dimensions) < len(dimensions):
            constraints.append(
                Conj(
                    list(possibility)
                    + [is_target_div_by_dim(target, Prod(known_dimensions))]
                )
            )
        else:
            constraints.append(
                Conj(
                    list(possibility)
                    + [BinConstraintD(Prod(dimensions), Prod(target), op_eq)]
                )
            )
    return Disj(constraints)


def broadcast_dim(
    first: list[Any],
    second: list[Any],
    result1: list[Any],
    result2: list[Any],
    index: int,
    padded: bool = False,
) -> Constraint:
    """The first input broadcasts at ``index`` because that dimension is one."""

    if first[index] is None and not padded:
        raise AssertionError("a missing dimension is only valid after padding")

    if padded:
        return Conj([
            BinConstraintD(result1[index], result2[index], op_eq),
            BinConstraintD(result2[index], second[index], op_eq),
        ])
    return Conj([
        BinConstraintD(first[index], 1, op_eq),
        BinConstraintD(result1[index], result2[index], op_eq),
        BinConstraintD(result2[index], second[index], op_eq),
    ])


def no_broadcast_dim_with_index(
    first: list[Any], second: list[Any], result1: list[Any], result2: list[Any], index: int
) -> Constraint:
    """Both inputs keep their own size at ``index``."""

    return Conj([
        Disj([
            Conj([
                BinConstraintD(first[index], 1, op_eq),
                BinConstraintD(second[index], 1, op_eq),
            ]),
            Conj([
                BinConstraintD(first[index], 1, op_neq),
                BinConstraintD(second[index], 1, op_neq),
            ]),
        ]),
        BinConstraintD(first[index], result1[index], op_eq),
        BinConstraintD(second[index], result2[index], op_eq),
    ])


def apply_padding(
    source: TVar,
    source_rank_two: Constraint,
    other: Constraint,
    other_rank_two: Constraint,
    other_dims: list[Any],
    result1: list[Any],
    result2: list[Any],
    counter: int,
) -> tuple[Constraint, int]:
    """Broadcasting branches where ``source`` has fewer dimensions than ``other``."""

    branches: list[Constraint] = []
    for rank in range(1, len(other_dims)):
        source_dims, counter = gen_tensor_dims(rank, counter)
        naturals = gen_nat_constraints(source_dims + other_dims + result1 + result2)
        source_type = BinConstraintT(source, TensorType(source_dims), op_eq)

        padding = len(other_dims) - rank
        simulated = [None] * padding
        if len(simulated + source_dims) != len(other_dims):
            raise AssertionError("padded dimensions must match the longer input")

        padded_slots = [
            broadcast_dim(simulated, other_dims, result1, result2, index, True)
            for index in range(padding)
        ]
        shared = generate_all_broadcasting_possibilities_no_padding(
            source_dims,
            other_dims[padding:],
            result1[padding:],
            result2[padding:],
        )
        branches.append(
            Conj([
                source_type,
                source_rank_two,
                other,
                other_rank_two,
                *padded_slots,
                shared,
                *naturals,
            ])
        )
    return Disj(branches), counter


def gen_lists_of_dims(
    tensor_count: int, rank: int, counter: int
) -> tuple[list[list[DVar]], int]:
    """One list of fresh dimension variables per tensor."""

    lists: list[list[DVar]] = []
    for _ in range(tensor_count):
        dimensions, counter = gen_tensor_dims(rank, counter)
        lists.append(dimensions)
    return lists, counter


def create_equality_constraints_for_broadcasting(
    input1: TVar,
    input2: TVar,
    result1: TVar,
    result2: TVar,
    dims1: list[DVar],
    dims2: list[DVar],
    result_dims1: list[DVar],
    result_dims2: list[DVar],
) -> list[Constraint]:
    """Tie the four tensors of a broadcasting step to their dimension lists."""

    return [
        BinConstraintT(input1, TensorType(dims1), op_eq),
        BinConstraintT(result1, TensorType(result_dims1), op_eq),
        BinConstraintT(input2, TensorType(dims2), op_eq),
        BinConstraintT(result2, TensorType(result_dims2), op_eq),
    ]


def gen_consistency_constraints(
    constraint: BinConstraintT, counter: int
) -> tuple[list[Constraint], int]:
    """Consistent tensors agree dimension by dimension at every candidate rank."""

    all_constraints: list[Constraint] = []
    for rank in range(1, MAX_TENSOR_RANK + 1):
        left_dims, counter = gen_tensor_dims(rank, counter)
        right_dims, counter = gen_tensor_dims(rank, counter)
        naturals = gen_nat_constraints(left_dims + right_dims)
        all_constraints.append(
            Conj(
                [
                    BinConstraintT(constraint.lhs, TensorType(left_dims), op_eq),
                    BinConstraintT(constraint.rhs, TensorType(right_dims), op_eq),
                    *[
                        BinConstraintD(left, right, op_consistency)
                        for left, right in zip(left_dims, right_dims)
                    ],
                    *naturals,
                ]
            )
        )
    return all_constraints, counter


def gen_greatest_upper_bound(
    constraint: TGreatestUpperBound, counter: int
) -> tuple[list[Constraint], int]:
    """The bound of two tensors is their dimension-wise bound, rank by rank."""

    all_constraints: list[Constraint] = []
    for rank in range(1, MAX_TENSOR_RANK + 1):
        first_dims, counter = gen_tensor_dims(rank, counter)
        second_dims, counter = gen_tensor_dims(rank, counter)
        result_dims, counter = gen_tensor_dims(rank, counter)
        parts: list[Constraint] = [
            BinConstraintT(constraint.rhs1, TensorType(first_dims), op_eq),
            BinConstraintT(constraint.rhs2, TensorType(second_dims), op_eq),
            BinConstraintT(constraint.res, TensorType(result_dims), op_eq),
            *gen_nat_constraints(first_dims + second_dims + result_dims),
        ]
        parts.extend(
            DGreatestUpperBound(result, first, second)
            for result, first, second in zip(result_dims, first_dims, second_dims)
        )
        all_constraints.append(Conj(parts))
    return all_constraints, counter


def generate_all_broadcasting_possibilities_no_padding(
    dims1: list[Any], dims2: list[Any], result1: list[Any], result2: list[Any]
) -> Constraint:
    """Every dimension either broadcasts from one side or is kept from both."""

    options: list[Constraint] = []
    for index in range(len(dims1)):
        options.append(
            Disj([
                broadcast_dim(dims1, dims2, result1, result2, index),
                broadcast_dim(dims2, dims1, result2, result1, index),
                no_broadcast_dim_with_index(dims1, dims2, result1, result2, index),
            ])
        )
    return Conj(options)


def gen_broadcasting_constraints(
    input1: TVar,
    input2: TVar,
    result1: TVar,
    result2: TVar,
    rank: int,
    counter: int,
) -> tuple[Constraint, Constraint, Constraint, list[Constraint], int]:
    """Broadcasting constraints for inputs of ``rank`` dimensions.

    Returns the branch without padding, the two padded branches, the dimension
    natural-number constraints and the advanced counter.
    """

    lists, counter = gen_lists_of_dims(4, rank, counter)
    dims1, dims2, result_dims1, result_dims2 = lists
    naturals = gen_nat_constraints(
        list(itertools.chain.from_iterable(lists))
    )

    ties = create_equality_constraints_for_broadcasting(
        input1, input2, result1, result2, dims1, dims2, result_dims1, result_dims2
    )
    without_padding = Conj([
        *ties,
        generate_all_broadcasting_possibilities_no_padding(
            dims1, dims2, result_dims1, result_dims2
        ),
    ])

    padded_first, counter = apply_padding(
        input1, ties[1], ties[2], ties[3], dims2, result_dims1, result_dims2, counter
    )
    padded_second, counter = apply_padding(
        input2, ties[3], ties[0], ties[1], dims1, result_dims2, result_dims1, counter
    )
    return without_padding, padded_first, padded_second, naturals, counter
