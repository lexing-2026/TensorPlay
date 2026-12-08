"""Shared fixtures for the distributed suites that need a process group.

The CPU checks run with a one-rank group: rendezvous, process-group options
and every collective entry point are all exercised, and the expected value of
a collective over a single rank is the input itself.
"""

import pytest

import tensorplay.distributed as dist


@pytest.fixture
def single_rank_group(tmp_path):
    """Initialise a fresh one-rank gloo group, then tear it down."""

    store = dist.FileStore(str(tmp_path / "store"))
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{tmp_path / 'rendezvous'}",
        world_size=1,
        rank=0,
        store=store,
    )
    try:
        yield dist
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
