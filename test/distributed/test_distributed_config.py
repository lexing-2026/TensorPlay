"""Runtime switches that distributed execution reads from the environment.

The module evaluates its variables at import time, so the tests drive the
helpers directly and save/restore the live values around each case.
"""

import pickle

import pytest

from tensorplay.distributed import config
from tensorplay.distributed import constants


@pytest.fixture(autouse=True)
def _restore_config():
    original = config.get_config_copy()
    try:
        yield
    finally:
        config.load_config(original)


# --- environment parsing ---------------------------------------------------


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "on"])
def test_truthy_environment_values_enable_a_switch(monkeypatch, value):
    monkeypatch.setenv("TP_TEST_SWITCH", value)

    assert config._env_bool("TP_TEST_SWITCH", False) is True


@pytest.mark.parametrize("value", ["0", "false", "False", " no ", "off"])
def test_falsy_environment_values_disable_a_switch(monkeypatch, value):
    monkeypatch.setenv("TP_TEST_SWITCH", value)

    assert config._env_bool("TP_TEST_SWITCH", True) is False


def test_a_missing_variable_uses_the_default(monkeypatch):
    monkeypatch.delenv("TP_TEST_SWITCH", raising=False)

    assert config._env_bool("TP_TEST_SWITCH", True) is True
    assert config._env_bool("TP_TEST_SWITCH", False) is False


@pytest.mark.parametrize("value", ["maybe", ""])
def test_an_unrecognised_environment_value_is_rejected(monkeypatch, value):
    monkeypatch.setenv("TP_TEST_SWITCH", value)

    with pytest.raises(ValueError, match="must be a boolean value"):
        config._env_bool("TP_TEST_SWITCH", False)


# --- configuration mapping -------------------------------------------------


def test_the_live_configuration_has_three_boolean_switches():
    values = config.get_config_copy()

    assert sorted(values) == [
        "compile_on_one_rank",
        "pipeline_per_direction_p2p",
        "use_torchcomms",
    ]
    assert all(isinstance(value, bool) for value in values.values())


def test_a_configuration_copy_is_detached_from_the_live_values():
    copy = config.get_config_copy()

    copy["compile_on_one_rank"] = not copy["compile_on_one_rank"]

    assert config.get_config_copy()["compile_on_one_rank"] is not copy[
        "compile_on_one_rank"
    ]


def test_changes_are_validated_before_they_are_applied():
    assert config._validate_changes({"compile_on_one_rank": True}) == {
        "compile_on_one_rank": True
    }
    with pytest.raises(TypeError, match="expected a mapping"):
        config._validate_changes(5)
    with pytest.raises(KeyError):
        config._validate_changes({"unknown_switch": True})
    with pytest.raises(TypeError, match="must be a bool"):
        config._validate_changes({"compile_on_one_rank": 1})


def test_a_saved_configuration_round_trips():
    state = config.save_config()

    assert isinstance(state, bytes)
    assert pickle.loads(state) == config.get_config_copy()

    config.load_config({"compile_on_one_rank": True})
    config.load_config(state)

    assert config.get_config_copy() == pickle.loads(state)


def test_a_configuration_can_be_loaded_from_a_mapping():
    config.load_config({"use_torchcomms": True})

    assert config.use_torchcomms is True
    assert config.get_config_copy()["use_torchcomms"] is True


@pytest.mark.parametrize(
    "value",
    [
        {"unknown_switch": True},
        {"compile_on_one_rank": "yes"},
    ],
)
def test_loading_validates_the_payload(value):
    with pytest.raises((KeyError, TypeError)):
        config.load_config(pickle.dumps(value))


# --- patching --------------------------------------------------------------


def test_a_patch_applies_on_entry_and_restores_on_exit():
    before = config.compile_on_one_rank

    with config.patch(compile_on_one_rank=not before) as result:
        assert result is None
        assert config.compile_on_one_rank is not before

    assert config.compile_on_one_rank is before


def test_a_patch_accepts_a_mapping():
    with config.patch({"use_torchcomms": True}):
        assert config.use_torchcomms is True


def test_a_patch_restores_values_after_an_exception():
    before = config.compile_on_one_rank

    with pytest.raises(RuntimeError):
        with config.patch(compile_on_one_rank=not before):
            raise RuntimeError("stop")

    assert config.compile_on_one_rank is before


def test_an_empty_patch_changes_nothing():
    before = config.get_config_copy()

    with config.patch():
        assert config.get_config_copy() == before


def test_a_patch_does_not_apply_before_it_is_entered():
    before = config.compile_on_one_rank
    context = config.patch(compile_on_one_rank=not before)

    assert config.compile_on_one_rank is before

    with context:
        assert config.compile_on_one_rank is not before


def test_a_patch_rejects_mixed_arguments():
    with pytest.raises(TypeError, match="arg2 requires a configuration name"):
        config.patch(None, True)
    with pytest.raises(TypeError, match="cannot combine positional"):
        config.patch("compile_on_one_rank", True, use_torchcomms=True)
    with pytest.raises(TypeError, match="cannot combine mapping"):
        config.patch({"compile_on_one_rank": True}, True)


def test_a_patch_rejects_an_unknown_name():
    with pytest.raises(KeyError):
        config.patch("unknown_switch", True)


# --- constants -------------------------------------------------------------


def test_the_default_process_group_timeout_is_half_an_hour():
    assert constants.default_pg_timeout.total_seconds() == 30 * 60
    assert constants.default_pg_nccl_timeout is None
    assert constants.__all__ == ["default_pg_timeout", "default_pg_nccl_timeout"]
