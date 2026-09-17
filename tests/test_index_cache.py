#!/usr/bin/env python
"""Tests for the index-cache helpers used by the dataset build paths.

These cover the build-then-load race fix: atomic writes (atomic_np_save)
and completeness validation (is_complete_npy), both in utils.py, and the
pre-load poll (_wait_for_index_files). They need only
numpy -- no torch, no MPI, no distributed init -- so the helpers are
extracted from the module sources by AST and exec'd against stub globals
rather than imported (importing either module pulls in torch and the rest
of the data stack).

Run: python tests/test_index_cache.py
"""

import ast
import os
import pickle
import sys
import tempfile
import threading
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
# atomic_np_save and is_complete_npy live in utils.py (shared by both data
# modules); the poll lives in data/gpt_dataset.py.
SOURCES = {
    os.path.join(ROOT, "blendcorpus", "utils.py"): (
        "atomic_np_save",
        "is_complete_npy",
    ),
    os.path.join(ROOT, "blendcorpus", "data", "gpt_dataset.py"): (
        "_wait_for_index_files",
    ),
}


def load_helpers(sources=None):
    """Extract the helper functions from source without importing the modules."""
    sources = SOURCES if sources is None else sources
    nodes = []
    for source, wanted in sources.items():
        tree = ast.parse(open(source).read())
        found = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in wanted
        ]
        missing = set(wanted) - {n.name for n in found}
        assert not missing, f"helpers not found in {source}: {sorted(missing)}"
        nodes.extend(found)

    class _FakeDist:
        @staticmethod
        def is_initialized():
            return False

        @staticmethod
        def get_rank():
            return 0

    class _FakeTorch:
        distributed = _FakeDist()

    namespace = {
        "os": os,
        "np": np,
        "time": time,
        "pickle": pickle,
        "torch": _FakeTorch(),
        "_INDEX_WAIT_TIMEOUT": 1800.0,
    }
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "<helpers>", "exec"), namespace
    )
    return (
        namespace["atomic_np_save"],
        namespace["is_complete_npy"],
        namespace["_wait_for_index_files"],
    )


atomic_np_save, is_complete_npy, wait_for_index_files = load_helpers()

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS: " if cond else "FAIL: ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def main():
    tmp = tempfile.mkdtemp()

    # --- _is_complete_npy ------------------------------------------------
    good = os.path.join(tmp, "good.npy")
    np.save(good, np.arange(1000, dtype=np.int64))
    check("complete .npy is accepted", is_complete_npy(good) is True)
    check("missing .npy suffix is inferred", is_complete_npy(good[:-4]) is True)
    check("absent file is rejected", is_complete_npy(os.path.join(tmp, "nope.npy")) is False)

    empty = os.path.join(tmp, "empty.npy")
    open(empty, "wb").close()
    check("zero-byte file is rejected", is_complete_npy(empty) is False)

    # The regression this validation exists for: an interrupted run (or a
    # pre-atomic-write version that np.save'd in place) leaves a truncated
    # index. os.path.isfile calls it a cache hit, so no rank rebuilds it and
    # every rank polls until timeout.
    truncated = os.path.join(tmp, "truncated.npy")
    with open(good, "rb") as fd:
        head = fd.read(60)
    with open(truncated, "wb") as fd:
        fd.write(head)
    check(
        "truncated file: isfile says yes, completeness says no",
        os.path.isfile(truncated) and is_complete_npy(truncated) is False,
    )

    # No .npy magic string => numpy falls back to pickle, which raises
    # UnpicklingError rather than OSError/ValueError.
    garbage = os.path.join(tmp, "garbage.npy")
    with open(garbage, "wb") as fd:
        fd.write(b"not a numpy file, no magic string here")
    check("non-npy garbage is rejected, not raised", is_complete_npy(garbage) is False)

    as_dir = os.path.join(tmp, "as_dir.npy")
    os.makedirs(as_dir)
    check("directory named *.npy is rejected, not raised", is_complete_npy(as_dir) is False)

    # --- _wait_for_index_files: writer_failed short-circuit --------------
    start = time.time()
    try:
        wait_for_index_files(
            [os.path.join(tmp, "never.npy")], timeout=999, writer_failed=True
        )
        err = None
    except Exception as exc:  # noqa: BLE001 - asserting on the type below
        err = exc
    elapsed = time.time() - start
    check(
        "writer failure raises at once instead of polling out the timeout",
        isinstance(err, RuntimeError) and elapsed < 1.0,
        f"{type(err).__name__} after {elapsed:.2f}s",
    )
    check(
        "writer-failure error names the missing path",
        err is not None and "never.npy" in str(err),
    )

    # _build_index_mappings has no rank gate: several ranks may build the
    # same index. If this rank's write failed but a peer's succeeded, the
    # complete file is usable and we must NOT fail the job.
    peer = os.path.join(tmp, "peer.npy")
    atomic_np_save(peer, np.arange(100, dtype=np.int64))
    start = time.time()
    try:
        wait_for_index_files([peer], timeout=5.0, writer_failed=True)
        err = None
    except Exception as exc:  # noqa: BLE001
        err = exc
    check(
        "writer failure is tolerated when a peer supplied a complete file",
        err is None and time.time() - start < 1.0,
        f"{type(err).__name__ if err else 'ok'}",
    )

    # --- _wait_for_index_files: timeout ----------------------------------
    start = time.time()
    try:
        wait_for_index_files([os.path.join(tmp, "absent.npy")], timeout=1.0, poll=0.1)
        err = None
    except Exception as exc:  # noqa: BLE001
        err = exc
    elapsed = time.time() - start
    check(
        "absent file times out",
        isinstance(err, TimeoutError) and 1.0 <= elapsed < 5.0,
        f"{type(err).__name__} after {elapsed:.2f}s",
    )

    try:
        wait_for_index_files([truncated], timeout=1.0, poll=0.1)
        err = None
    except Exception as exc:  # noqa: BLE001
        err = exc
    check("a truncated file never satisfies the poll", isinstance(err, TimeoutError))

    start = time.time()
    wait_for_index_files([good], timeout=5.0, poll=0.1)
    check("an already-complete file returns promptly", time.time() - start < 0.5)

    # --- poll releases when a concurrent writer finishes -----------------
    late = os.path.join(tmp, "late.npy")
    expected = np.arange(50000, dtype=np.int64)

    def write_late():
        time.sleep(0.6)
        atomic_np_save(late, expected)

    writer = threading.Thread(target=write_late)
    writer.start()
    start = time.time()
    wait_for_index_files([late], timeout=10.0, poll=0.05)
    elapsed = time.time() - start
    writer.join()
    check("poll unblocks once the writer's atomic save lands", 0.5 < elapsed < 5.0, f"{elapsed:.2f}s")
    check("concurrently written array is intact", np.array_equal(np.load(late), expected))

    # --- readers never observe a torn file during atomic rewrites --------
    churn = os.path.join(tmp, "churn.npy")
    atomic_np_save(churn, np.arange(100000, dtype=np.int64))
    stop = threading.Event()
    torn = []

    def rewrite():
        while not stop.is_set():
            atomic_np_save(churn, np.arange(100000, dtype=np.int64))

    def read():
        for _ in range(300):
            if not is_complete_npy(churn):
                torn.append(1)

    rewriter = threading.Thread(target=rewrite)
    reader = threading.Thread(target=read)
    rewriter.start()
    reader.start()
    reader.join()
    stop.set()
    rewriter.join()
    check("no torn read across concurrent atomic rewrites", not torn, f"{len(torn)} torn reads")

    print()
    if FAILURES:
        print("FAILED: " + ", ".join(FAILURES))
        return 1
    print("All index-cache helper tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
