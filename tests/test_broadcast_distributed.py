"""Distributed test for broadcast_data_in_model_parallel_group (gloo, 2 ranks).

Covers the no-DeepSpeed device-selection path: the helper must resolve the
broadcast device from the group's collective backend, broadcast from the
group-local source rank of the model-parallel group (not global rank 0),
and return identical tensors on every rank.

Run: pytest tests/test_broadcast_distributed.py
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _run(rank, world_size, init_file, marker):
    os.environ["TORCH_DEVICE"] = "cpu"
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    import blendcorpus.parallel_state as mpu

    # Two ranks in one tensor-parallel group; rank 0 is the source. The
    # helper broadcasts within the TP group, so rank 1 must end up with
    # rank 0's tensors.
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=1,
    )
    data = {
        "weight": torch.arange(24, dtype=torch.float32).reshape(4, 6),
        "bias": torch.arange(4, dtype=torch.float32),
    }
    # Every key must share datatype (the implementation torch.cat's them).
    # Non-source ranks may hold different values; the broadcast fills them.
    if rank != 0:
        data = {
            "weight": torch.zeros(4, 6, dtype=torch.float32),
            "bias": torch.zeros(4, dtype=torch.float32),
        }
    out = mpu.broadcast_data_in_model_parallel_group(
        ["weight", "bias"], data, torch.float32
    )
    torch.distributed.barrier()
    np.savez(
        f"{marker}.{rank}.npz",
        weight=out["weight"].numpy(),
        bias=out["bias"].numpy(),
        weight_shape=np.array(list(out["weight"].shape)),
        bias_shape=np.array(list(out["bias"].shape)),
    )
    torch.distributed.destroy_process_group()


def test_broadcast_model_parallel_cpu(tmp_path):
    init_file = os.path.join(str(tmp_path), "init")
    marker = os.path.join(str(tmp_path), "out")
    torch.multiprocessing.spawn(
        _run, args=(2, init_file, marker), nprocs=2, join=True
    )
    expected_weight = torch.arange(24, dtype=torch.float32).reshape(4, 6).numpy()
    expected_bias = torch.arange(4, dtype=torch.float32).numpy()
    for rank in (0, 1):
        got = np.load(f"{marker}.{rank}.npz")
        np.testing.assert_array_equal(got["weight"], expected_weight)
        np.testing.assert_array_equal(got["bias"], expected_bias)


def _run_nonzero_src_group(rank, world_size, init_file, marker):
    """4 ranks, TP=2, so TP group 1 = global ranks {2, 3} excludes global 0.

    The group-local source rank is global rank 2; the old code broadcast from
    global rank 0, which is not in this group at all, and compared the
    group-local rank (0 or 1) against a global source rank -- so group 1
    received garbage or deadlocked.
    """
    os.environ["TORCH_DEVICE"] = "cpu"
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    import blendcorpus.parallel_state as mpu

    mpu.initialize_model_parallel(
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=1,
    )
    if torch.distributed.get_rank(group=mpu.get_tensor_model_parallel_group()) == 0:
        data = {
            "weight": torch.full((2, 3), float(rank) + 1.0, dtype=torch.float32),
            "bias": torch.full((2,), float(rank) + 10.0, dtype=torch.float32),
        }
    else:
        data = {
            "weight": torch.zeros(2, 3, dtype=torch.float32),
            "bias": torch.zeros(2, dtype=torch.float32),
        }
    out = mpu.broadcast_data_in_model_parallel_group(
        ["weight", "bias"], data, torch.float32
    )
    torch.distributed.barrier()
    np.savez(
        f"{marker}.{rank}.npz",
        weight=out["weight"].numpy(),
        bias=out["bias"].numpy(),
    )
    torch.distributed.destroy_process_group()


def test_broadcast_tp_group_without_global_rank_zero(tmp_path):
    init_file = os.path.join(str(tmp_path), "init_nonzero")
    marker = os.path.join(str(tmp_path), "out_nonzero")
    torch.multiprocessing.spawn(
        _run_nonzero_src_group, args=(4, init_file, marker), nprocs=4, join=True
    )
    # Group 1 (global ranks 2 and 3) sources from global rank 2, whose
    # tensors hold value 3.0 / 12.0 (rank + 1, rank + 10).
    for rank in (2, 3):
        got = np.load(f"{marker}.{rank}.npz")
        np.testing.assert_array_equal(got["weight"], np.full((2, 3), 3.0, dtype=np.float32))
        np.testing.assert_array_equal(got["bias"], np.full((2,), 12.0, dtype=np.float32))
    # Group 0 (global ranks 0 and 1) sources from global rank 0.
    for rank in (0, 1):
        got = np.load(f"{marker}.{rank}.npz")
        np.testing.assert_array_equal(got["weight"], np.full((2, 3), 1.0, dtype=np.float32))
        np.testing.assert_array_equal(got["bias"], np.full((2,), 10.0, dtype=np.float32))
