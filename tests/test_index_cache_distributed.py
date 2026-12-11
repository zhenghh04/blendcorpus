"""Distributed tests for the index-cache writer-failure propagation.

These exercise wait_for_index_files under a real 2-process gloo group to
cover the cases the single-process tests cannot: rank 0 failing while
other ranks wait, and the delayed-peer-success interleaving. They need
torch with the gloo backend, but no GPUs.

Run: pytest tests/test_index_cache_distributed.py
"""

import os
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from blendcorpus.utils import atomic_np_save, wait_for_index_files


def _scenario_all_builders_failed(rank, target, marker):
    # Every rank that took the build branch failed: nobody will publish,
    # so pure waiters must fail fast too rather than poll the full timeout.
    try:
        wait_for_index_files(
            [target], timeout=30.0, poll=0.05,
            local_failed=True, local_builds=True,
        )
        outcome = "no-raise"
    except RuntimeError:
        outcome = "raised"
    _report(marker, rank, outcome)


def _scenario_sole_writer_fails(rank, target, marker):
    # Rank 0 is the only builder and fails; rank 1 only waits. Rank 1 must
    # not poll for the full timeout waiting for files rank 0 will never
    # publish. Rank 0 raises too (its own writes failed).
    start = time.monotonic()
    try:
        if rank == 0:
            wait_for_index_files(
                [target], timeout=30.0, poll=0.05,
                local_failed=True, local_builds=True,
            )
        else:
            wait_for_index_files(
                [target], timeout=30.0, poll=0.05,
                local_failed=False, local_builds=False,
            )
        outcome = "no-raise"
    except RuntimeError:
        outcome = f"raised after {time.monotonic() - start:.2f}s"
    _report(marker, rank, outcome)


def _scenario_slow_peer_publish(rank, target, marker):
    # Rank 0 builds slowly and succeeds; rank 1 failed its own write.
    # Rank 1 must NOT raise: the peer's late publish is what it waits for,
    # and it wins over the sibling's local failure.
    if rank == 0:
        time.sleep(1.0)
        atomic_np_save(target, np.arange(100, dtype=np.int64))
        wait_for_index_files(
            [target], timeout=30.0, poll=0.05,
            local_failed=False, local_builds=True,
        )
        _report(marker, rank, "ok")
        return
    try:
        wait_for_index_files(
            [target], timeout=30.0, poll=0.05,
            local_failed=True, local_builds=True,
        )
        outcome = "ok"
    except RuntimeError:
        outcome = "raised"
    _report(marker, rank, outcome)


def _scenario_mixed_builder_success_and_failure(rank, target, marker):
    # Both ranks build; rank 1 fails but rank 0 publishes. The all-reduce
    # reports builds=2, failed=1, so waiters keep polling and the good file
    # satisfies everyone.
    try:
        if rank == 0:
            time.sleep(0.5)
            atomic_np_save(target, np.arange(100, dtype=np.int64))
            wait_for_index_files(
                [target], timeout=30.0, poll=0.05,
                local_failed=False, local_builds=True,
            )
        else:
            wait_for_index_files(
                [target], timeout=30.0, poll=0.05,
                local_failed=True, local_builds=True,
            )
        outcome = "ok"
    except RuntimeError:
        outcome = "raised"
    _report(marker, rank, outcome)


def _scenario_no_builder_times_out(rank, target, marker):
    # Nobody took the build branch and no file exists: plain timeout.
    try:
        wait_for_index_files(
            [target], timeout=2.0, poll=0.05,
            local_failed=False, local_builds=False,
        )
        outcome = "ok"
    except TimeoutError:
        outcome = "timeout"
    _report(marker, rank, outcome)


_SCENARIOS = {
    "all_builders_failed": _scenario_all_builders_failed,
    "sole_writer_fails": _scenario_sole_writer_fails,
    "slow_peer_publish": _scenario_slow_peer_publish,
    "mixed_builder_success_and_failure": _scenario_mixed_builder_success_and_failure,
    "no_builder_times_out": _scenario_no_builder_times_out,
}


def _report(marker, rank, outcome):
    with open(f"{marker}.{rank}", "w") as f:
        f.write(outcome)


def _run(rank, world_size, init_file, scenario, target, marker):
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        _SCENARIOS[scenario](rank, target, marker)
    finally:
        torch.distributed.destroy_process_group()


def _spawn(tmp_path, scenario, target, world_size=2):
    init_file = os.path.join(str(tmp_path), "init")
    marker = os.path.join(str(tmp_path), "outcome")
    torch.multiprocessing.spawn(
        _run,
        args=(world_size, init_file, scenario, target, marker),
        nprocs=world_size,
        join=True,
    )
    return marker


def _read_marker(marker, ranks=(0, 1)):
    outcomes = []
    for rank in ranks:
        with open(f"{marker}.{rank}") as f:
            outcomes.append(f.read())
    return outcomes


def test_all_builders_failed_raises_on_all_ranks(tmp_path):
    target = str(tmp_path / "absent.npy")
    marker = _spawn(tmp_path, "all_builders_failed", target)
    assert _read_marker(marker) == ["raised", "raised"]


def test_waiter_fails_fast_when_sole_writer_fails(tmp_path):
    target = str(tmp_path / "absent.npy")
    marker = _spawn(tmp_path, "sole_writer_fails", target)
    for outcome in _read_marker(marker):
        assert outcome.startswith("raised after ")
        # Fail-fast: far below the 30s timeout.
        assert float(outcome.split("after ")[1].rstrip("s")) < 10.0


def test_slow_peer_publish_wins_over_sibling_failure(tmp_path):
    target = str(tmp_path / "idx.npy")
    marker = _spawn(tmp_path, "slow_peer_publish", target)
    assert _read_marker(marker, ranks=(1,)) == ["ok"]


def test_mixed_builder_success_and_failure_uses_peer_publish(tmp_path):
    target = str(tmp_path / "idx.npy")
    marker = _spawn(tmp_path, "mixed_builder_success_and_failure", target)
    assert _read_marker(marker) == ["ok", "ok"]


def test_no_builder_anywhere_times_out(tmp_path):
    target = str(tmp_path / "missing.npy")
    marker = _spawn(tmp_path, "no_builder_times_out", target)
    assert _read_marker(marker) == ["timeout", "timeout"]
