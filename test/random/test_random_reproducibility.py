"""Random number generation: reproducibility, generators and determinism.

Two generators are in play.  The global generator is seeded with
``manual_seed`` and drives the module-level factories; a :class:`Generator`
owns an independent stream.  The suite checks that seeding restores a stream,
that generators do not disturb each other, and that the determinism toggle
round-trips.
"""

import pytest

import tensorplay as tp


def _same(left, right):
    return bool((left == right).all().item())


def test_manual_seed_repeats_global_stream():
    tp.manual_seed(1234)
    first = (
        tp.rand(8),
        tp.randn(8),
        tp.randint(0, 100, (8,)),
        tp.randperm(8),
    )
    tp.manual_seed(1234)
    second = (
        tp.rand(8),
        tp.randn(8),
        tp.randint(0, 100, (8,)),
        tp.randperm(8),
    )
    for left, right in zip(first, second):
        assert _same(left, right)


def test_different_seeds_produce_different_streams():
    tp.manual_seed(1)
    first = tp.rand(16)
    tp.manual_seed(2)
    second = tp.rand(16)
    assert not _same(first, second)


def test_initial_seed_reports_last_seed():
    tp.manual_seed(99)
    assert tp.initial_seed() == 99


def test_seed_returns_a_seed():
    value = tp.seed()
    assert isinstance(value, int)
    assert tp.initial_seed() == value


def test_get_and_set_rng_state_restores_the_stream():
    tp.manual_seed(7)
    state = tp.get_rng_state()
    expected = tp.rand(6)
    tp.set_rng_state(state)
    assert _same(tp.rand(6), expected)


def test_rng_state_roundtrips_through_a_copy():
    tp.manual_seed(11)
    state = tp.get_rng_state()
    copied = state.clone()
    expected = tp.rand(4)
    tp.set_rng_state(copied)
    assert _same(tp.rand(4), expected)


def test_generator_is_independent_of_the_global_stream():
    generator = tp.Generator()
    generator.manual_seed(5)
    state = generator.get_state()

    tp.manual_seed(999)
    first = tp.rand(4, generator=generator)

    generator.set_state(state)
    # Advancing the global stream must not change the generator's output.
    tp.manual_seed(7)
    tp.rand(10)
    assert _same(tp.rand(4, generator=generator), first)


def test_generator_state_roundtrip():
    generator = tp.Generator()
    generator.manual_seed(21)
    state = generator.get_state()
    expected = tp.randn(6, generator=generator)

    generator.set_state(state)
    assert _same(tp.randn(6, generator=generator), expected)


@pytest.mark.parametrize(
    "factory",
    [
        lambda g: tp.rand(5, generator=g),
        lambda g: tp.randn(5, generator=g),
        lambda g: tp.randint(0, 50, (5,), generator=g),
        lambda g: tp.randperm(5, generator=g),
        lambda g: tp.normal(0.0, 1.0, (5,), generator=g),
    ],
)
def test_generator_factories_are_reproducible(factory):
    first_generator = tp.Generator()
    first_generator.manual_seed(3)
    second_generator = tp.Generator()
    second_generator.manual_seed(3)
    assert _same(factory(first_generator), factory(second_generator))


def test_dropout_is_reproducible_under_a_seed():
    tp.manual_seed(3)
    first = tp.nn.functional.dropout(tp.ones(20), p=0.5, training=True)
    tp.manual_seed(3)
    second = tp.nn.functional.dropout(tp.ones(20), p=0.5, training=True)
    assert _same(first, second)


def test_dropout_in_eval_mode_is_identity():
    tensor = tp.ones(5)
    assert tp.nn.functional.dropout(tensor, p=0.5, training=False).tolist() == tensor.tolist()


def test_dropout_scaling():
    tp.manual_seed(0)
    result = tp.nn.functional.dropout(tp.ones(1000), p=0.25, training=True)
    # Surviving entries are scaled by 1 / (1 - p) and the rest are zero.
    expected = 1.0 / 0.75
    for value in result.tolist():
        assert value == 0.0 or abs(value - expected) < 1e-6


def test_deterministic_algorithms_toggle_roundtrips():
    original = tp.are_deterministic_algorithms_enabled()
    try:
        tp.use_deterministic_algorithms(True)
        assert tp.are_deterministic_algorithms_enabled()
        assert not tp.is_deterministic_algorithms_warn_only_enabled()

        tp.use_deterministic_algorithms(True, warn_only=True)
        assert tp.are_deterministic_algorithms_enabled()
        assert tp.is_deterministic_algorithms_warn_only_enabled()

        tp.use_deterministic_algorithms(False)
        assert not tp.are_deterministic_algorithms_enabled()
    finally:
        tp.use_deterministic_algorithms(original)


def test_deterministic_algorithms_rejects_non_bool():
    with pytest.raises(TypeError):
        tp.use_deterministic_algorithms("yes")
