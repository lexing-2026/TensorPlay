"""Package internals: dependency graph, directory tree, glob and import helpers.

The archive round trips are covered by the other package suites.  The pieces
checked here are the deterministic building blocks the exporter and importer
compose: the dependency digraph, the file-structure tree, include/exclude
matching, the source dependency scanner, and the small importlib helpers.
"""

import os
import types

import pytest

from tensorplay.package._digraph import DiGraph
from tensorplay.package._directory_reader import DirectoryReader
from tensorplay.package._importlib import (
    _normalize_line_endings,
    _normalize_path,
    _resolve_name,
    _sanity_check,
)
from tensorplay.package._mangling import (
    PackageMangler,
    demangle,
    get_mangle_prefix,
    is_mangled,
)
from tensorplay.package.file_structure_representation import (
    Directory,
    _create_directory_from_file_list,
)
from tensorplay.package.find_file_dependencies import find_files_source_depends_on
from tensorplay.package.glob_group import GlobGroup
from tensorplay.package.importer import (
    OrderedImporter,
    sys_importer,
)


# ---------------------------------------------------------------------------
# dependency graph
# ---------------------------------------------------------------------------


def _diamond():
    graph = DiGraph()
    graph.add_edge("a", "b")
    graph.add_edge("a", "c")
    graph.add_edge("b", "d")
    graph.add_edge("c", "d")
    return graph


def test_add_edge_creates_both_endpoints():
    graph = DiGraph()
    graph.add_edge("u", "v")
    assert "u" in graph and "v" in graph
    assert list(graph.successors("u")) == ["v"]
    assert list(graph.predecessors("v")) == ["u"]


def test_add_node_merges_attributes():
    graph = DiGraph()
    graph.add_node("n", size=1)
    graph.add_node("n", color="red")
    assert graph.nodes["n"] == {"size": 1, "color": "red"}


def test_nodes_iterate_in_insertion_order():
    graph = DiGraph()
    for name in ("c", "a", "b"):
        graph.add_node(name)
    assert list(graph) == ["c", "a", "b"]


def test_edges_yields_every_pair():
    graph = _diamond()
    assert set(graph.edges) == {
        ("a", "b"),
        ("a", "c"),
        ("b", "d"),
        ("c", "d"),
    }


def test_unknown_node_lookups_raise_value_error():
    graph = DiGraph()
    graph.add_node("a")
    with pytest.raises(ValueError, match="not in the digraph"):
        list(graph.successors("missing"))
    with pytest.raises(ValueError, match="not in the digraph"):
        list(graph.predecessors("missing"))


def test_contains_handles_unhashable_values():
    graph = DiGraph()
    graph.add_node("a")
    assert "a" in graph
    assert [] not in graph


def test_forward_closure_includes_the_source():
    graph = _diamond()
    assert graph.forward_transitive_closure(["a"]) == {"a", "b", "c", "d"}


def test_backward_closure_walks_predecessors():
    graph = _diamond()
    assert graph.backward_transitive_closure(["d"]) == {"a", "b", "c", "d"}


def test_closure_of_a_leaf_is_itself():
    graph = _diamond()
    assert graph.forward_transitive_closure(["d"]) == {"d"}


def test_all_paths_returns_a_dot_subgraph():
    graph = _diamond()
    dot = graph.all_paths("a", "d")
    assert dot.startswith("digraph G")
    assert '"a" -> "b"' in dot
    assert '"b" -> "d"' in dot
    assert '"c" -> "d"' in dot


def test_all_paths_is_empty_when_dst_is_unreachable():
    graph = DiGraph()
    graph.add_edge("a", "b")
    subgraph = graph.all_paths("b", "a")
    assert list(subgraph) == []
    assert "->" not in subgraph.to_dot()


def test_first_path_follows_the_earliest_inserted_predecessor():
    graph = _diamond()
    assert graph.first_path("d") == ["a", "b", "d"]


def test_to_dot_renders_every_edge():
    dot = _diamond().to_dot()
    assert "rankdir = LR" in dot
    assert "node [shape=box]" in dot
    assert dot.count("->") == 4


# ---------------------------------------------------------------------------
# directory tree
# ---------------------------------------------------------------------------


def test_directory_add_and_find_files():
    root = Directory("root", True)
    root._add_file("a/b.py")
    assert root.has_file("a/b.py")
    assert root.has_file("a")
    assert not root.has_file("a/missing.py")


def test_directory_is_dir_flags_follow_the_path():
    root = Directory("root", True)
    root._add_file("pkg/mod.py")
    assert root.children["pkg"].is_dir is True
    assert root.children["pkg"].children["mod.py"].is_dir is False


def test_directory_string_renders_a_tree():
    root = Directory("root", True)
    root._add_file("a/b.py")
    root._add_file("d.py")
    rendered = str(root)
    assert rendered.startswith("\u2500\u2500\u2500 root")
    assert "b.py" in rendered and "d.py" in rendered


def test_create_directory_from_file_list_filters_by_include():
    root = _create_directory_from_file_list(
        "root", ["a/b.py", "a/c.txt", "d.py"], include="**/*.py", exclude=()
    )
    assert root.has_file("a/b.py")
    assert root.has_file("d.py")
    assert not root.has_file("a/c.txt")


def test_create_directory_from_file_list_honours_exclude():
    root = _create_directory_from_file_list(
        "root",
        ["a/b.py", "a/private/c.py"],
        include="a/**",
        exclude="a/private/**",
    )
    assert root.has_file("a/b.py")
    assert not root.has_file("a/private/c.py")


def test_create_directory_from_file_list_can_skip_everything():
    root = _create_directory_from_file_list("root", ["a/b.py"], include="other/**")
    assert root.children == {}


# ---------------------------------------------------------------------------
# glob matching
# ---------------------------------------------------------------------------


def test_double_wildcard_matches_zero_or_more_segments():
    group = GlobGroup("a.**")
    assert group.matches("a")
    assert group.matches("a.b")
    assert group.matches("a.b.c")
    assert not group.matches("ab")


def test_single_wildcard_matches_one_segment():
    group = GlobGroup("a.*")
    assert group.matches("a.b")
    assert not group.matches("a.b.c")
    assert not group.matches("a")


def test_wildcard_matches_an_empty_string():
    group = GlobGroup("a*b")
    assert group.matches("ab")
    assert group.matches("axxb")
    assert not group.matches("a.b")


def test_multiple_include_patterns_are_a_union():
    group = GlobGroup(["alpha.*", "beta.**"])
    assert group.matches("alpha.one")
    assert group.matches("beta.a.b")
    assert not group.matches("gamma.one")


def test_exclude_patterns_win_over_include():
    group = GlobGroup("pkg.**", exclude="pkg.private.**")
    assert group.matches("pkg.api")
    assert not group.matches("pkg.private.key")


def test_glob_group_uses_the_separator_it_was_given():
    group = GlobGroup("data/**/*.txt", separator="/")
    assert group.matches("data/a/file.txt")
    assert group.matches("data/file.txt")
    assert not group.matches("data/file.dat")


def test_glob_group_repr_reports_the_patterns():
    text = repr(GlobGroup("pkg.*", exclude="pkg.private.*"))
    assert "pkg.*" in text
    assert "pkg.private.*" in text


def test_double_wildcard_must_be_a_whole_segment():
    with pytest.raises(ValueError, match="entire path segment"):
        GlobGroup("a**b")
    with pytest.raises(ValueError, match="entire path segment"):
        GlobGroup("a.***")


def test_bare_double_wildcard_matches_everything():
    group = GlobGroup("**")
    assert all(group.matches(name) for name in ("a", "a.b", "a.b.c"))


def test_bare_single_wildcard_matches_one_segment_only():
    group = GlobGroup("*")
    assert group.matches("a")
    assert group.matches("ab")
    assert not group.matches("a.b")


# ---------------------------------------------------------------------------
# source dependency scanner
# ---------------------------------------------------------------------------


def test_scanner_collects_plain_imports():
    assert find_files_source_depends_on(
        "import os\nimport os.path\n", "pkg"
    ) == [("os", None), ("os.path", None)]


def test_scanner_collects_from_imports():
    refs = find_files_source_depends_on("from pkg import helper\n", "pkg")
    assert refs == [("pkg", "helper")]


def test_scanner_resolves_relative_imports():
    refs = find_files_source_depends_on(
        "from . import sibling\nfrom .. import parent\n", "pkg.sub"
    )
    assert ("pkg.sub", "sibling") in refs
    assert ("pkg", "parent") in refs


def test_scanner_records_star_imports_as_module_references():
    assert find_files_source_depends_on("from pkg import *\n", "pkg") == [("pkg", None)]


def test_scanner_sees_dunder_import_calls():
    refs = find_files_source_depends_on("__import__('os.path')\n", "pkg")
    assert ("os.path", None) in refs


def test_scanner_reads_the_fromlist_keyword():
    refs = find_files_source_depends_on(
        "__import__('os', fromlist=['path'])\n", "pkg"
    )
    assert refs == [("os", "path")]


def test_scanner_ignores_unreadable_import_calls():
    assert find_files_source_depends_on("__import__()\n", "pkg") == []


def test_scanner_propagates_invalid_source():
    with pytest.raises(SyntaxError):
        find_files_source_depends_on("def broken(:\n", "pkg")


# ---------------------------------------------------------------------------
# import helpers
# ---------------------------------------------------------------------------


def test_resolve_name_joins_relative_packages():
    assert _resolve_name("c", "a.b", 1) == "a.b.c"
    assert _resolve_name("c", "a.b", 2) == "a.c"
    assert _resolve_name("", "a.b", 1) == "a.b"


def test_resolve_name_rejects_too_deep_a_relative_import():
    with pytest.raises(ValueError, match="beyond top-level"):
        _resolve_name("c", "a", 2)


def test_sanity_check_rejects_negative_level():
    with pytest.raises(ValueError):
        _sanity_check("x", None, -1)


def test_sanity_check_rejects_an_empty_name():
    with pytest.raises(ValueError):
        _sanity_check("", "pkg", 0)


def test_sanity_check_requires_a_package_for_relative_imports():
    with pytest.raises(ImportError):
        _sanity_check("x", "", 1)


def test_normalize_path_accepts_a_bare_file_name():
    assert _normalize_path("module.py") == "module.py"


def test_normalize_path_rejects_nested_paths():
    with pytest.raises(ValueError):
        _normalize_path("dir/module.py")


def test_normalize_line_endings_unifies_crlf_and_cr():
    assert _normalize_line_endings(b"a\r\nb\rc\n") == b"a\nb\nc\n"


# ---------------------------------------------------------------------------
# mangling
# ---------------------------------------------------------------------------


def test_mangler_round_trips_its_own_names():
    mangler = PackageMangler()
    name = mangler.mangle("pkg.mod")
    assert name.endswith(".pkg.mod")
    assert mangler.demangle(name) == "pkg.mod"


def test_mangler_passes_through_foreign_names():
    first = PackageMangler()
    second = PackageMangler()
    assert second.demangle(first.mangle("pkg.mod")) != "pkg.mod"


def test_mangler_rejects_an_empty_name():
    with pytest.raises(AssertionError):
        PackageMangler().mangle("")


def test_module_level_demangle_handles_any_prefix():
    assert demangle("<tensorplay_package_7>.a.b") == "a.b"
    assert demangle("<tensorplay_package_7>") == ""
    assert demangle("plain.mod") == "plain.mod"


def test_mangle_prefix_detection():
    assert is_mangled("<tensorplay_package_2>.a")
    assert not is_mangled("a.b")
    assert get_mangle_prefix("<tensorplay_package_2>.a.b") == "<tensorplay_package_2>"
    assert get_mangle_prefix("a.b") == "a.b"


def test_mangler_parents_are_unique():
    assert PackageMangler().parent_name() != PackageMangler().parent_name()


# ---------------------------------------------------------------------------
# importers
# ---------------------------------------------------------------------------


def test_sys_importer_finds_a_function_by_name():
    module_name, name = sys_importer.get_name(os.path.join)
    assert (module_name, name) == ("posixpath", "join")


def test_sys_importer_accepts_an_explicit_name():
    assert sys_importer.get_name(os.path.join, "join") == ("posixpath", "join")


def test_ordered_importer_delegates_to_the_first_match():
    combined = OrderedImporter(sys_importer)
    assert combined.import_module("os").__name__ == "os"
    assert combined.get_name(os.path.join) == ("posixpath", "join")


def test_ordered_importer_rejects_non_importers():
    with pytest.raises(TypeError, match="not an Importer"):
        OrderedImporter(42).import_module("os")


def test_ordered_importer_skips_empty_package_placeholders():
    dummy = types.ModuleType("dummy")
    dummy.__tensorplay_package__ = True
    dummy.__path__ = []
    dummy.__file__ = None
    assert OrderedImporter()._is_package_dummy(dummy) is True
    assert OrderedImporter()._is_package_dummy(types.ModuleType("real")) is False


def test_ordered_importer_reports_a_missing_module():
    with pytest.raises(ModuleNotFoundError):
        OrderedImporter(sys_importer).import_module("definitely_missing_module_xyz")


# ---------------------------------------------------------------------------
# directory reader
# ---------------------------------------------------------------------------


def test_directory_reader_requires_a_path(tmp_path):
    with pytest.raises(TypeError):
        DirectoryReader(123)
    with pytest.raises(FileNotFoundError):
        DirectoryReader(tmp_path / "missing")


def test_directory_reader_reads_and_lists_records(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("value = 1\n")
    reader = DirectoryReader(tmp_path)
    assert reader.has_record("pkg/mod.py")
    assert reader.get_record("pkg/mod.py") == b"value = 1\n"
    assert "pkg/mod.py" in reader.get_all_records()


def test_directory_reader_reports_missing_records_as_key_errors(tmp_path):
    reader = DirectoryReader(tmp_path)
    assert reader.has_record("nope.py") is False
    with pytest.raises(KeyError):
        reader.get_record("nope.py")


def test_directory_reader_rejects_escaping_names(tmp_path):
    reader = DirectoryReader(tmp_path)
    with pytest.raises(KeyError, match="outside the package directory"):
        reader.get_record("../escape.py")
    with pytest.raises(KeyError, match="invalid record name"):
        reader.get_record("")


def test_directory_reader_serialization_id(tmp_path):
    (tmp_path / ".data").mkdir()
    (tmp_path / ".data" / "serialization_id").write_text("abc123")
    reader = DirectoryReader(tmp_path)
    assert reader.serialization_id() == "abc123"


def test_directory_reader_missing_serialization_id_is_empty(tmp_path):
    assert DirectoryReader(tmp_path).serialization_id() == ""


def test_directory_reader_is_a_context_manager(tmp_path):
    with DirectoryReader(tmp_path) as reader:
        assert isinstance(reader, DirectoryReader)
    reader.close()
