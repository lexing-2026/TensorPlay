"""The FA3/FA4 registry: what it lists, and what activation reports.

This build keeps a named registry of flash-attention implementations so a
provider can be written against a stable contract.  What it does not have is a
way for a Python module to replace the native attention operators that
``scaled_dot_product_attention`` dispatches to, so activation is expected to
stop with a diagnostic saying so rather than with a registry miss.  Both the
provider contract and that diagnostic are pinned here.  Activation runs in a
subprocess because it touches process-wide dispatcher state.
"""

import importlib.util
import os
import subprocess
import sys

import pytest

import tensorplay as tp
from tensorplay.nn.attention import (
    activate_flash_attention_impl,
    current_flash_attention_impl,
    list_flash_attention_impls,
    restore_flash_attention_impl,
)


_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# The two provider shapes the loaders accept when the raw entries live on the
# module instead of being registered as ``tensorplay.ops.<ns>.fwd/bwd``.
_FA3_PROVIDER = """
def fwd(*args, **kwargs):
    return None


def bwd(*args, **kwargs):
    return None
"""

_FA4_PROVIDER = """
def _flash_attn_fwd(*args, **kwargs):
    return None


def _flash_attn_bwd(*args, **kwargs):
    return None
"""


def _installed(module_name):
    return importlib.util.find_spec(module_name) is not None


def _write_provider(root, files):
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return str(root)


def _run_activation(provider_root, impl):
    script = (
        "from tensorplay.nn.attention import activate_flash_attention_impl\n"
        "try:\n"
        f"    activate_flash_attention_impl({impl!r})\n"
        "except NotImplementedError as exc:\n"
        "    print('NOTIMPL', exc)\n"
        "else:\n"
        "    print('ACTIVATED')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (provider_root, _REPO_ROOT, env.get("PYTHONPATH")) if part
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_flash_attention_impls_are_listed():
    assert list_flash_attention_impls() == ["FA3", "FA4"]


@pytest.mark.skipif(
    _installed("flash_attn_interface"), reason="FA3 provider is installed"
)
def test_fa3_activation_names_the_missing_provider():
    with pytest.raises(ModuleNotFoundError, match="flash_attn_interface"):
        activate_flash_attention_impl("FA3")
    assert current_flash_attention_impl() is None
    assert tp._C._get_fa3_sdp_enabled() is False


@pytest.mark.skipif(_installed("flash_attn"), reason="FA4 provider is installed")
def test_fa4_activation_names_the_missing_provider():
    with pytest.raises(ModuleNotFoundError, match="flash_attn"):
        activate_flash_attention_impl("FA4")
    assert current_flash_attention_impl() is None
    assert tp._C._get_fa4_sdp_enabled() is False


@pytest.mark.parametrize(
    "impl,files",
    [
        ("FA3", {"flash_attn_interface.py": _FA3_PROVIDER}),
        (
            "FA4",
            {
                "flash_attn/__init__.py": "",
                "flash_attn/cute/__init__.py": "",
                "flash_attn/cute/interface.py": _FA4_PROVIDER,
            },
        ),
    ],
)
def test_activation_with_a_provider_reports_the_native_bridge(tmp_path, impl, files):
    provider_root = _write_provider(tmp_path, files)
    result = _run_activation(provider_root, impl)

    assert result.returncode == 0, result.stderr
    # The provider contract was met, so the failure has to name the real
    # reason rather than the first native operator the registry could not find.
    assert "NOTIMPL" in result.stdout
    assert "native plugin bridge" in result.stdout
    assert "unknown operator 'tp::" in result.stdout


def test_restore_without_an_active_impl_keeps_the_default():
    restore_flash_attention_impl(_raise_warn=False)
    assert current_flash_attention_impl() is None
    assert tp._C._get_fa3_sdp_enabled() is False
    assert tp._C._get_fa4_sdp_enabled() is False
