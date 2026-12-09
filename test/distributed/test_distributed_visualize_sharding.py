"""Sharding visualisation helpers."""

import sys

import pytest

from tensorplay.distributed.tensor.debug import _visualize_sharding as viz


# --- colors ----------------------------------------------------------------

def test_a_color_tuple_becomes_an_upper_case_hex_string():
    assert viz._canonicalize_color((1.0, 0.5, 0.0)) == "#FF7F00"


def test_a_color_string_is_kept_verbatim():
    assert viz._canonicalize_color("#abcdef") == "#abcdef"


def test_light_backgrounds_get_dark_text():
    assert viz._get_text_color("#FFFFFF") == "#000000"
    assert viz._get_text_color("#FFFF00") == "#000000"


def test_dark_backgrounds_get_light_text():
    assert viz._get_text_color("#000000") == "#ffffff"
    assert viz._get_text_color("#0000FF") == "#ffffff"


def test_a_color_iterator_yields_one_value_per_cell():
    assert list(viz.make_color_iter(lambda index: index * 2, 2, 3)) == [0, 2, 4, 6, 8, 10]


# --- tables ----------------------------------------------------------------

def test_a_table_has_one_row_and_column_per_range():
    text = viz._create_table(
        [((0, 1), (0, 2), 0), ((2, 3), (0, 2), 1)], device_kind="cpu"
    )

    assert "Row 0-1" in text
    assert "Row 2-3" in text
    assert "Col 0-2" in text
    assert "cpu:0" in text
    assert "cpu:1" in text


def test_devices_sharing_a_block_are_joined():
    text = viz._create_table(
        [((0, 0), (0, 0), 0), ((0, 0), (0, 0), 1)], device_kind="gpu"
    )

    assert "gpu:0,1" in text


def test_the_table_falls_back_without_the_formatter(monkeypatch):
    monkeypatch.setitem(sys.modules, "tabulate", None)

    text = viz._create_table([((0, 1), (0, 2), 0)], device_kind="cpu")

    assert text.splitlines()[0] == " | Col 0-2"
    assert "Row 0-1" in text
    assert "cpu:0" in text


# --- mesh flattening -------------------------------------------------------

def test_a_nested_mesh_is_flattened_in_order():
    assert viz._flatten_mesh([0, [1, 2], 3]) == [0, 1, 2, 3]


def test_a_scalar_mesh_entry_is_wrapped():
    assert viz._flatten_mesh(5) == [5]
    assert viz._flatten_mesh((2, 3)) == [2, 3]


# --- visualisation ---------------------------------------------------------

class Mesh:
    def __init__(self, coordinate=(0,), local_ranks=(0,), shape=(1,), ranks=(0,)):
        self.mesh = ranks
        self.shape = shape
        self.ndim = len(shape)
        self.device_type = "cpu"
        self._coordinate = coordinate
        self._local_ranks = local_ranks

    def get_coordinate(self):
        return self._coordinate

    def get_local_rank(self, mesh_dim=0):
        return self._local_ranks[mesh_dim]


class FakeDTensor:
    def __init__(self, shape=(4, 3), mesh=None, placements=None):
        self.shape = shape
        self.device_mesh = mesh or Mesh()
        self.placements = placements or []

    def numel(self):
        product = 1
        for size in self.shape:
            product *= size
        return product


def patch_blocks(monkeypatch, blocks):
    captured = {}

    def compute(shape, mesh_shape, coordinate, placements):
        captured["args"] = (shape, mesh_shape, coordinate, placements)
        return blocks[coordinate]

    monkeypatch.setattr(viz, "_compute_local_shape_and_global_offset", compute)
    return captured


def test_an_empty_tensor_is_ignored(capsys):
    viz.visualize_sharding(FakeDTensor(shape=(0, 3)))

    assert capsys.readouterr().out == ""


def test_more_than_two_dimensions_are_rejected():
    with pytest.raises(RuntimeError, match="only 1D or 2D"):
        viz.visualize_sharding(FakeDTensor(shape=(2, 2, 2)))


def test_a_mesh_without_a_coordinate_is_ignored(capsys):
    viz.visualize_sharding(FakeDTensor(mesh=Mesh(coordinate=None)))

    assert capsys.readouterr().out == ""


def test_only_rank_zero_of_each_axis_prints(capsys):
    viz.visualize_sharding(FakeDTensor(mesh=Mesh(local_ranks=(1,))))

    assert capsys.readouterr().out == ""


def test_the_header_and_table_are_printed(monkeypatch, capsys):
    blocks = {(0,): ((2, 3), (0, 0)), (1,): ((2, 3), (2, 0))}
    patch_blocks(monkeypatch, blocks)

    viz.visualize_sharding(
        FakeDTensor(mesh=Mesh(shape=(2,), ranks=(0, 1))), header="My header"
    )

    out = capsys.readouterr().out
    assert out.splitlines()[0] == "My header"
    assert "cpu:0" in out
    assert "cpu:1" in out


def test_a_one_dimensional_value_is_shown_as_one_column(monkeypatch, capsys):
    captured = patch_blocks(monkeypatch, {(0,): ((3,), (0,))})

    viz.visualize_sharding(FakeDTensor(shape=(3,), mesh=Mesh()))

    out = capsys.readouterr().out
    assert "Row 0-2" in out
    assert "Col 0-0" in out
    assert captured["args"][0] == (3,)


def test_the_rich_renderer_is_used_when_available(monkeypatch):
    recorded = {}

    def render(shape, shards, device_kind="", scale=1.0, min_width=9, max_width=80):
        recorded.update(shape=shape, shards=shards, device_kind=device_kind)

    patch_blocks(monkeypatch, {(0,): ((4, 3), (0, 0))})
    monkeypatch.setattr(viz, "_create_rich_table", render)

    viz.visualize_sharding(FakeDTensor(mesh=Mesh()), use_rich=True)

    assert recorded["shape"] == (4, 3)
    assert recorded["device_kind"] == "cpu"
    assert recorded["shards"] == [((0, 3), (0, 2), 0)]


def test_rich_can_be_requested_without_being_installed(monkeypatch, capsys):
    patch_blocks(monkeypatch, {(0,): ((4, 3), (0, 0))})
    real_find_spec = viz.importlib.util.find_spec

    def missing_rich(name):
        if name == "rich":
            return None
        return real_find_spec(name)

    monkeypatch.setattr(viz.importlib.util, "find_spec", missing_rich)

    viz.visualize_sharding(FakeDTensor(mesh=Mesh()), use_rich=True)

    assert "cpu:0" in capsys.readouterr().out


def test_a_missing_formatter_is_an_error(monkeypatch):
    patch_blocks(monkeypatch, {(0,): ((4, 3), (0, 0))})
    monkeypatch.setattr(viz, "_create_table", None)
    monkeypatch.setattr(
        viz.importlib.util, "find_spec", lambda name: None
    )

    with pytest.raises(ValueError, match="requires either rich or tabulate"):
        viz.visualize_sharding(FakeDTensor(mesh=Mesh()))
