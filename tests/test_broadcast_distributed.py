"""Distributed test for broadcast_data_in_model_parallel_group (gloo, 2 ranks).

Covers the no-DeepSpeed device-selection path: the helper must resolve the
device via ezpz, broadcast from the source rank of the model-parallel
group, and return identical tensors on every rank.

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
