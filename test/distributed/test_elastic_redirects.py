"""Standard-stream redirection descriptors for worker groups."""

import sys

import pytest

from tensorplay.distributed.elastic.multiprocessing import redirects


# --- stream flags ----------------------------------------------------------


def test_stream_flags_cover_the_three_standard_channels():
    assert redirects.Std.NONE == 0
    assert redirects.Std.OUT == 1
    assert redirects.Std.ERR == 2
    assert redirects.Std.ALL == 3


@pytest.mark.parametrize("text, value", [("0", 0), ("1", 1), ("2", 2), ("3", 3)])
def test_a_single_digit_parses_to_one_flag(text, value):
    assert redirects.Std.from_str(text) == redirects.Std(value)


def test_a_two_part_map_is_expanded_to_three_ranks():
    # A two-part specification repeats its value for the trailing ranks.
    assert redirects.Std.from_str("0:1") == {
        0: redirects.Std.NONE,
        1: redirects.Std.OUT,
        2: redirects.Std.OUT,
    }


def test_a_three_part_map_maps_each_rank():
    assert redirects.Std.from_str("0:1:1") == {
        0: redirects.Std.NONE,
        1: redirects.Std.OUT,
        2: redirects.Std.OUT,
    }


def test_the_default_keyword_is_skipped_but_shifts_the_ranks():
    # The skipped ``default`` entry still occupies a position, so the values
    # land on ranks one and two.
    assert redirects.Std.from_str("default:2") == {
        1: redirects.Std.ERR,
        2: redirects.Std.ERR,
    }


def test_a_comma_separated_map_keys_by_rank():
    assert redirects.Std.from_str("0:1,2:3") == {
        0: redirects.Std.OUT,
        2: redirects.Std.ALL,
    }


def test_an_unknown_rank_value_is_rejected():
    with pytest.raises(ValueError, match="Invalid std redirection value"):
        redirects.Std.from_str("0:x")


def test_too_many_parts_are_rejected():
    with pytest.raises(ValueError, match="Invalid std redirection map"):
        redirects.Std.from_str("1:2:3:4")


def test_an_unknown_multi_part_value_is_rejected():
    with pytest.raises(ValueError, match="Invalid std redirection value"):
        redirects.Std.from_str("0:1:x")


def test_a_numeric_value_beyond_the_named_flags_is_still_accepted():
    assert redirects.Std.from_str("4") == 4


# --- expansion -------------------------------------------------------------


def test_one_flag_expands_to_every_local_rank():
    assert redirects.to_map(redirects.Std.ALL, 3) == {
        0: redirects.Std.ALL,
        1: redirects.Std.ALL,
        2: redirects.Std.ALL,
    }


def test_a_rank_map_is_completed_with_none():
    assert redirects.to_map(
        {0: redirects.Std.OUT, 2: redirects.Std.ERR}, 3
    ) == {
        0: redirects.Std.OUT,
        1: redirects.Std.NONE,
        2: redirects.Std.ERR,
    }


def test_extra_ranks_in_a_map_are_ignored():
    assert redirects.to_map({5: redirects.Std.OUT}, 2) == {
        0: redirects.Std.NONE,
        1: redirects.Std.NONE,
    }


# --- redirect specs --------------------------------------------------------


def test_the_default_redirect_uses_one_mode_for_both_streams():
    configured = redirects.Redirects.from_default(redirects.Std.OUT)

    assert configured.stdouts == redirects.Std.OUT
    assert configured.stderrs == redirects.Std.OUT


def test_an_arrow_specifies_streams_separately():
    configured = redirects.Redirects.from_str("1->2")

    assert configured.stdouts == redirects.Std.OUT
    assert configured.stderrs == redirects.Std.ERR


def test_a_plain_spec_applies_to_both_streams():
    configured = redirects.Redirects.from_str("3")

    assert configured.stdouts == redirects.Std.ALL
    assert configured.stderrs == redirects.Std.ALL


# --- platform helpers ------------------------------------------------------


def test_the_c_runtime_is_available_on_supported_platforms():
    if sys.platform == "darwin":
        assert redirects.get_libc() is None
    else:
        assert redirects.get_libc() is not None


def test_the_c_stream_handles_are_available_when_the_runtime_is():
    if redirects.libc is None:
        assert redirects._c_std("stdout") is None
        assert redirects._c_std("stderr") is None
    else:
        assert redirects._c_std("stdout") is not None
        assert redirects._c_std("stderr") is not None


def test_an_unknown_c_stream_is_rejected():
    with pytest.raises(ValueError, match="unknown standard stream"):
        redirects._c_std("stdin")


def test_the_python_streams_resolve_to_the_process_streams():
    assert redirects._python_std("stdout") is sys.stdout
    assert redirects._python_std("stderr") is sys.stderr


# --- descriptor redirection ------------------------------------------------


def test_stdout_can_be_redirected_to_a_file(tmp_path):
    target = tmp_path / "stdout.txt"

    with redirects.redirect("stdout", str(target)):
        print("redirected text")

    assert target.read_text(encoding="utf-8") == "redirected text\n"


def test_stdout_is_restored_after_the_context(tmp_path):
    target = tmp_path / "stdout.txt"
    original = sys.stdout

    with redirects.redirect_stdout(str(target)):
        pass

    assert sys.stdout is original


def test_stderr_can_be_redirected_to_a_file(tmp_path):
    target = tmp_path / "stderr.txt"

    with redirects.redirect_stderr(str(target)):
        print("to stderr", file=sys.stderr)

    assert target.read_text(encoding="utf-8") == "to stderr\n"
