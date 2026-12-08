"""Argument actions that read defaults from ``PET_`` environment variables."""

import argparse

import pytest

from tensorplay.distributed.argparse_util import check_env, env


def parser_with(*arguments):
    parser = argparse.ArgumentParser()
    for args, kwargs in arguments:
        parser.add_argument(*args, **kwargs)
    return parser


def test_a_plain_option_falls_back_to_its_default(monkeypatch):
    monkeypatch.delenv("PET_FOO", raising=False)
    parser = parser_with((("-f", "--foo"), {"action": env, "default": "bar"}))

    assert parser.parse_args([]).foo == "bar"
    assert parser.parse_args(["-f", "baz"]).foo == "baz"


def test_the_environment_supplies_the_default(monkeypatch):
    monkeypatch.setenv("PET_FOO", "from_env")
    parser = parser_with((("-f", "--foo"), {"action": env, "default": "bar"}))

    assert parser.parse_args([]).foo == "from_env"


def test_the_longest_option_name_selects_the_variable(monkeypatch):
    monkeypatch.setenv("PET_LONG", "value")
    parser = parser_with((("-s", "--long"), {"action": env}))

    assert parser.parse_args([]).long == "value"


def test_a_required_option_is_satisfied_by_the_environment(monkeypatch):
    monkeypatch.setenv("PET_FOO", "from_env")
    parser = parser_with((("-f", "--foo"), {"action": env, "required": True}))

    assert parser.parse_args([]).foo == "from_env"


def test_a_required_option_without_a_value_is_rejected(monkeypatch):
    monkeypatch.delenv("PET_FOO", raising=False)
    parser = parser_with((("-f", "--foo"), {"action": env, "required": True}))

    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_a_flag_defaults_to_false(monkeypatch):
    monkeypatch.delenv("PET_VERBOSE", raising=False)
    parser = parser_with(((("--verbose",)), {"action": check_env}))

    assert parser.parse_args([]).verbose is False
    assert parser.parse_args(["--verbose"]).verbose is True


def test_a_flag_can_default_to_true(monkeypatch):
    monkeypatch.delenv("PET_VERBOSE", raising=False)
    parser = parser_with(((("--verbose",)), {"action": check_env, "default": True}))

    assert parser.parse_args([]).verbose is True
    assert parser.parse_args(["--verbose"]).verbose is True


@pytest.mark.parametrize(("value", "expected"), [("1", True), ("0", False)])
def test_the_environment_sets_a_flag(monkeypatch, value, expected):
    monkeypatch.setenv("PET_VERBOSE", value)
    parser = parser_with(((("--verbose",)), {"action": check_env}))

    assert parser.parse_args([]).verbose is expected
