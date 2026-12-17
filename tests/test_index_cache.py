"""Tests for the index-cache helpers used by the dataset build paths.

These cover the build-then-load race fix: atomic writes (atomic_np_save),
completeness validation (is_complete_npy), and the pre-load poll with
writer-failure propagation (wait_for_index_files). All three live in
blendcorpus.utils and are imported directly -- no source extraction.

Run: pytest tests/test_index_cache.py
"""

import os
import pickle
import threading
import time

import numpy as np
import pytest

from blendcorpus.utils import (
    atomic_np_save,
    is_complete_npy,
    wait_for_index_files,
)


# --- is_complete_npy --------------------------------------------------------


def test_complete_file_is_accepted(tmp_path):
    good = tmp_path / "good.npy"
    np.save(good, np.arange(1000, dtype=np.int64))
    assert is_complete_npy(str(good)) is True


def test_missing_suffix_is_inferred(tmp_path):
    good = tmp_path / "good.npy"
    np.save(good, np.arange(10, dtype=np.int64))
    assert is_complete_npy(str(good)[: -len(".npy")]) is True


def test_absent_file_is_rejected(tmp_path):
    assert is_complete_npy(str(tmp_path / "nope.npy")) is False


def test_empty_file_is_rejected(tmp_path):
    empty = tmp_path / "empty.npy"
    empty.write_bytes(b"")
    assert is_complete_npy(str(empty)) is False


def test_truncated_file_is_rejected(tmp_path):
    # The regression this validation exists for: an interrupted run (or a
    # pre-atomic-write version that np.save'd in place) leaves a truncated
    # file. os.path.isfile calls it a cache hit, so no rank rebuilds it and
    # every rank polls until timeout.
    good = tmp_path / "good.npy"
    np.save(good, np.arange(1000, dtype=np.int64))
    truncated = tmp_path / "truncated.npy"
    truncated.write_bytes(good.read_bytes()[:60])
    assert os.path.isfile(truncated)
    assert is_complete_npy(str(truncated)) is False


def test_non_numpy_garbage_is_rejected_not_raised(tmp_path):
    # numpy falls back to pickle for files lacking the .npy magic string,
    # raising UnpicklingError (not OSError/ValueError).
    garbage = tmp_path / "garbage.npy"
    garbage.write_bytes(b"not a numpy file, no magic string here")
    assert is_complete_npy(str(garbage)) is False


def test_directory_named_npy_is_rejected(tmp_path):
    d = tmp_path / "as_dir.npy"
    d.mkdir()
    assert is_complete_npy(str(d)) is False


# --- atomic_np_save ---------------------------------------------------------


def test_atomic_save_roundtrip(tmp_path):
    target = tmp_path / "arr.npy"
    atomic_np_save(str(target), np.arange(100, dtype=np.int64))
    np.testing.assert_array_equal(np.load(target), np.arange(100))
    # No temp files are left behind.
    assert os.listdir(tmp_path) == ["arr.npy"]


def test_atomic_save_no_torn_reads_under_rewrite(tmp_path):
    target = tmp_path / "churn.npy"
    atomic_np_save(str(target), np.arange(100000, dtype=np.int64))
    stop = threading.Event()
    torn = []

    def rewrite():
        while not stop.is_set():
            atomic_np_save(str(target), np.arange(100000, dtype=np.int64))

    def read():
        for _ in range(100):
            if not is_complete_npy(str(target)):
                torn.append(1)

    rewriter = threading.Thread(target=rewrite)
    reader = threading.Thread(target=read)
    rewriter.start()
    reader.start()
    reader.join()
    stop.set()
    rewriter.join()
    assert not torn, f"{len(torn)} torn reads observed"


# --- wait_for_index_files: single-process behavior -------------------------


def test_writer_failure_raises_fast_single_process(tmp_path):
    missing = tmp_path / "never.npy"
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="never.npy"):
        wait_for_index_files([str(missing)], timeout=999, local_failed=True, local_builds=True)
    assert time.monotonic() - start < 1.0


def test_peer_success_is_used_when_local_write_failed(tmp_path):
    # A rank whose own write failed must still succeed when a peer has
    # published a complete file (checked before the wait even starts).
    peer = tmp_path / "peer.npy"
    atomic_np_save(str(peer), np.arange(100, dtype=np.int64))
    start = time.monotonic()
    wait_for_index_files([str(peer)], timeout=5.0, local_failed=True, local_builds=True)
    assert time.monotonic() - start < 1.0


def test_default_is_pure_poll_even_when_local_build_failed(tmp_path):
    """In a distributed job the default must not use local flags.

    `_build_index_mappings` is reached a data-dependent number of times per
    rank, so it calls wait_for_index_files with propagate_failure=False.
    A local build failure must NOT abort the wait there: another rank may
    independently build the same cache entry and publish a complete file.
    The distributed regression is in test_index_cache_distributed.py; this
    checks the single-process contract stays fail-fast (no peers exist).
    """
    missing = tmp_path / "never.npy"
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="never.npy"):
        wait_for_index_files(
            [str(missing)], timeout=999, poll=0.05,
            local_failed=True, local_builds=True,
        )
    assert time.monotonic() - start < 1.0


def test_propagate_failure_opt_in_still_fails_fast(tmp_path):
    # The opt-in path must still raise immediately for a failed builder.
    missing = tmp_path / "never.npy"
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="never.npy"):
        wait_for_index_files(
            [str(missing)], timeout=999, poll=0.05,
            local_failed=True, local_builds=True, propagate_failure=True,
        )
    assert time.monotonic() - start < 1.0


def test_absent_file_times_out(tmp_path):
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        wait_for_index_files([str(tmp_path / "absent.npy")], timeout=1.0, poll=0.1)
    assert time.monotonic() - start >= 1.0


def test_truncated_file_never_satisfies_poll(tmp_path):
    good = tmp_path / "good.npy"
    np.save(good, np.arange(1000, dtype=np.int64))
    truncated = tmp_path / "truncated.npy"
    truncated.write_bytes(good.read_bytes()[:60])
    with pytest.raises(TimeoutError):
        wait_for_index_files([str(truncated)], timeout=1.0, poll=0.1)


def test_already_complete_file_returns_promptly(tmp_path):
    good = tmp_path / "good.npy"
    np.save(good, np.arange(10, dtype=np.int64))
    start = time.monotonic()
    wait_for_index_files([str(good)], timeout=5.0, poll=0.1)
    assert time.monotonic() - start < 0.5


def test_poll_unblocks_when_writer_finishes(tmp_path):
    late = tmp_path / "late.npy"
    expected = np.arange(50000, dtype=np.int64)

    def write_late():
        time.sleep(0.5)
        atomic_np_save(str(late), expected)

    writer = threading.Thread(target=write_late)
    writer.start()
    start = time.monotonic()
    wait_for_index_files([str(late)], timeout=10.0, poll=0.05)
    elapsed = time.monotonic() - start
    writer.join()
    assert 0.4 < elapsed < 5.0
    np.testing.assert_array_equal(np.load(late), expected)


def test_wait_uses_monotonic_clock(tmp_path, monkeypatch):
    # A wall-clock jump forward must not shorten the timeout.
    class FakeTime:
        def __init__(self):
            self.now = 1_000_000.0

        def monotonic(self):
            self.now += 1000.0  # each call jumps 1000s forward
            return self.now

        def time(self):
            return self.now

        def sleep(self, seconds):
            pass

    fake = FakeTime()
    import blendcorpus.utils as utils

    monkeypatch.setattr(utils, "time", fake)
    with pytest.raises(TimeoutError):
        wait_for_index_files([str(tmp_path / "absent.npy")], timeout=60.0, poll=0.01)


def test_collective_device_mapping():
    """The advisory all-reduce must place its tensor where the backend can run it."""
    import blendcorpus.utils as utils

    assert utils._collective_device("nccl") == "cuda"
    assert utils._collective_device("xccl") == "xpu"
    assert utils._collective_device("ccl") == "xpu"
    assert utils._collective_device("xpu") == "xpu"
    assert utils._collective_device("gloo") == "cpu"
    assert utils._collective_device("NCCL") == "cuda"
    assert utils._collective_device(None) is None
    assert utils._collective_device("mpi") is None


def test_collective_device_verified_raises_for_missing_accelerator(monkeypatch):
    import blendcorpus.utils as utils

    monkeypatch.setattr(utils, "_device_available", lambda device: False)
    with pytest.raises(RuntimeError):
        utils._collective_device_verified("nccl", "test collective", on_mismatch="raise")
    # Advisory path degrades to CPU instead of raising.
    assert utils._collective_device_verified("nccl", "test collective", on_mismatch="cpu") == "cpu"
