"""Context-parallel ring attention helpers.

The checks exercise the causal-behaviour table, key-value rotation selection,
partial updates and the guarded entry points without launching several ranks.
"""

import pytest

import tensorplay as tp
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor.experimental._context_parallel import (
    _attention as attention,
)


@pytest.fixture(autouse=True)
def _process_group(single_rank_group):
    """Every mesh needs an initialised group, even for a single rank."""

    return single_rank_group


def cpu_mesh(shape=(1,), names=("tp",)):
    return init_device_mesh("cpu", shape, mesh_dim_names=names)


# --- causal behaviour ------------------------------------------------------

def test_causal_behaviour_is_derived_from_rank_and_iteration(monkeypatch):
    monkeypatch.setattr(attention._cp_options, "enable_load_balance", False)

    assert (
        attention._is_causal_behavior(rank=0, world_size=4, i=0, is_causal=False)
        == attention._CausalBehavior.NOT_IS_CAUSAL
    )

    ranks = [
        [attention._CausalBehavior.IS_CAUSAL, attention._CausalBehavior.SKIP],
        [attention._CausalBehavior.IS_CAUSAL, attention._CausalBehavior.NOT_IS_CAUSAL],
    ]
    for rank, iters in enumerate(ranks):
        for i, behavior in enumerate(iters):
            assert (
                attention._is_causal_behavior(
                    rank=rank, world_size=2, i=i, is_causal=True
                )
                == behavior
            )


def test_causal_behaviour_skips_the_skip_branch_under_load_balancing(monkeypatch):
    monkeypatch.setattr(attention._cp_options, "enable_load_balance", True)

    for rank in range(2):
        assert (
            attention._is_causal_behavior(
                rank=rank, world_size=2, i=0, is_causal=True
            )
            == attention._CausalBehavior.IS_CAUSAL
        )
        assert (
            attention._is_causal_behavior(
                rank=rank, world_size=2, i=1, is_causal=True
            )
            == attention._CausalBehavior.NOT_IS_CAUSAL
        )


# --- key-value rotation ----------------------------------------------------

def test_create_rotater_reads_the_requested_method():
    assert isinstance(
        attention._create_rotater(None, 2, attention._RotateMethod.ALL_TO_ALL),
        attention._AllToAllRotater,
    )
    assert isinstance(
        attention._create_rotater(None, 2, attention._RotateMethod.ALL_GATHER),
        attention._AllGatherRotater,
    )


def test_create_rotater_reads_the_default_method(monkeypatch):
    monkeypatch.setattr(attention._cp_options, "rotate_method", attention._RotateMethod.ALL_TO_ALL)

    assert isinstance(attention._create_rotater(None, 2), attention._AllToAllRotater)


def test_create_rotater_rejects_unknown_methods():
    with pytest.raises(NotImplementedError, match="Unknown method"):
        attention._create_rotater(None, 2, "unknown")


def test_set_rotate_method_maps_strings_to_enum_values(monkeypatch):
    monkeypatch.setattr(attention._cp_options, "rotate_method", attention._RotateMethod.ALL_GATHER)

    attention.set_rotate_method("alltoall")
    assert attention._cp_options.rotate_method == attention._RotateMethod.ALL_TO_ALL

    attention.set_rotate_method("allgather")
    assert attention._cp_options.rotate_method == attention._RotateMethod.ALL_GATHER


def test_set_rotate_method_rejects_unknown_strings():
    with pytest.raises(NotImplementedError, match="does not support"):
        attention.set_rotate_method("unknown")


# --- partial update --------------------------------------------------------

def test_partial_update_adds_the_new_chunk():
    original = tp.tensor([[1.0, 2.0, 3.0, 4.0]])
    new = tp.tensor([[9.0, 9.0]])

    result = attention._partial_update(original, new, 1, 2, 0, True)

    assert result.tolist() == [[10.0, 11.0, 3.0, 4.0]]


def test_partial_update_replaces_the_new_chunk():
    original = tp.tensor([[1.0, 2.0, 3.0, 4.0]])
    new = tp.tensor([[9.0, 9.0]])

    result = attention._partial_update(original, new, 1, 2, 0, False)

    assert result.tolist() == [[9.0, 9.0, 3.0, 4.0]]


def test_partial_update_validates_the_chunk_shape():
    original = tp.tensor([[1.0, 2.0, 3.0]])
    new = tp.tensor([[9.0, 9.0, 9.0]])

    with pytest.raises(AssertionError):
        attention._partial_update(original, new, 1, 2, 0, True)


# --- merger ----------------------------------------------------------------

def test_merger_results_require_a_step():
    merger = attention._SDPAMerger(True, 2)

    with pytest.raises(AssertionError):
        merger.results()


# --- guards ----------------------------------------------------------------

def test_context_parallel_requires_a_buffer():
    with pytest.raises(ValueError, match="at least one buffer"):
        with attention.context_parallel(cpu_mesh()):
            pass


def test_context_parallel_requires_matching_seq_dims():
    with pytest.raises(ValueError, match="same number of elements"):
        with attention.context_parallel(
            cpu_mesh(), buffers=[tp.ones(2)], buffer_seq_dims=[]
        ):
            pass


def test_context_parallel_rejects_non_subset_no_restore_buffers():
    with pytest.raises(ValueError, match="subset of buffers"):
        with attention.context_parallel(
            cpu_mesh(),
            buffers=[tp.ones(2)],
            buffer_seq_dims=[0],
            no_restore_buffers={tp.zeros(2)},
        ):
            pass


def test_context_parallel_unshard_without_buffers_returns_empty():
    assert attention.context_parallel_unshard(cpu_mesh(), [], []) == []


def test_context_parallel_unshard_validates_seq_dims():
    with pytest.raises(ValueError, match="same number of elements"):
        attention.context_parallel_unshard(cpu_mesh(), [tp.ones(2)], [])


def test_context_parallel_shard_validates_seq_dims():
    with pytest.raises(ValueError, match="same number of elements"):
        attention._context_parallel_shard(None, [tp.ones(2)], [1, 2])


# --- output wrapping -------------------------------------------------------

def test_attention_output_wrap_without_values_returns_results():
    assert attention._attention_output_wrap("fn", ("a", "b"), []) == ("a", "b")


def test_attention_output_wrap_keeps_non_tensors():
    value = object()

    assert attention._attention_output_wrap("fn", value, [tp.ones(2)]) is value


# --- parallel style --------------------------------------------------------

def test_context_parallel_style_records_its_arguments():
    style = attention._ContextParallel(
        seq_dim=2, attention_type=attention._ContextParallel.AttentionType.SDPA
    )

    assert style.seq_dim == 2
    assert style.attention_type == attention._ContextParallel.AttentionType.SDPA


def test_context_parallel_style_applies_sdpa_hooks():
    mesh = cpu_mesh()

    class Module:
        def __init__(self):
            self.hooks = []

        def register_forward_pre_hook(self, *args, **kwargs):
            self.hooks.append("pre")

        def register_forward_hook(self, *args, **kwargs):
            self.hooks.append("post")

    module = Module()

    result = attention._ContextParallel(
        seq_dim=2, attention_type=attention._ContextParallel.AttentionType.SDPA
    )._apply(module, mesh)

    assert result is module
    assert module.hooks == ["pre", "post"]


def test_context_parallel_style_rejects_unknown_attention_types():
    with pytest.raises(ValueError, match="Unknown attention type"):
        attention._ContextParallel(seq_dim=2, attention_type="unknown")._apply(
            object(), cpu_mesh()
        )