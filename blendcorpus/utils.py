# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

"""Utility functions used throughout Megatron core"""

from functools import reduce

import math
import operator
import pickle
import time

import numpy as np
import torch
from typing import Optional
import logging
import os

# How long wait_for_index_files polls before giving up. A cold build of a
# large corpus index legitimately takes many minutes, so the default is
# generous; override with BLENDCORPUS_INDEX_WAIT_TIMEOUT (seconds) when a
# site knows its builds are faster and wants to fail sooner.
_INDEX_WAIT_TIMEOUT = float(os.environ.get("BLENDCORPUS_INDEX_WAIT_TIMEOUT", 1800.0))
logger = logging.getLogger(__name__)

# torch.distributed backend -> the device type its collectives must run on.
# The failure-flag all-reduce allocates its tensor on the collective's
# device; NCCL refuses CPU tensors outright, and the XPU backends shipped by
# the XPU wheels are named "xccl" (and older releases "ccl"), which a naive
# {"nccl": "cuda", "xpu": "xpu"} lookup would miss -- landing on CPU and
# failing the collective, i.e. silently degrading to poll-only on exactly the
# XPU stack this repo targets.
_BACKEND_DEVICE_TYPES = {
    "nccl": "cuda",
    "ccl": "xpu",
    "xccl": "xpu",
    "xpu": "xpu",
    "gloo": "cpu",
}


def _collective_device(backend):
    """Device a collective tensor must live on for `backend`, or None.

    None means "unknown backend -- let the caller assume CPU", which matches
    gloo. Never guess an accelerator for a backend we do not recognize:
    picking CUDA for a mystery backend on a CPU-only node would be worse
    than picking CPU and letting the all-reduce fail advisably.
    """
    if not backend:
        return None
    return _BACKEND_DEVICE_TYPES.get(backend.lower())


def _device_available(device_type):
    """True if this torch build has the accelerator for `device_type`.

    `torch.xpu`/`torch.cuda` may not exist on a build without that backend
    compiled in, so a plain getattr can return None -- probe defensively.
    """
    if device_type == "cpu":
        return True
    module = getattr(torch, device_type, None)
    checker = getattr(module, "is_available", None) if module is not None else None
    if checker is None:
        return False
    try:
        return bool(checker())
    except Exception:
        return False


def _collective_device_verified(backend, what, on_mismatch="cpu"):
    """Device a collective on `backend` must run on, verified usable.

    `on_mismatch` chooses what happens when the backend's accelerator is not
    available to this process: "cpu" silently gives back CPU (advisory paths
    only), "raise" raises (required collectives, where a silent CPU tensor
    would fail the collective for a misleading reason).
    """
    device = _collective_device(backend) or "cpu"
    if _device_available(device):
        return device
    if on_mismatch == "cpu":
        return "cpu"
    raise RuntimeError(
        f"backend {backend!r} requires {device} collectives but torch.{device} "
        f"is unavailable for {what}"
    )

_DLIO_PROFILER_EXIST = True
_DFTRACER_EXIST = True

try:
    import dftracer  # type:ignore
except Exception:
    _DFTRACER_EXIST = False

try:
    import dlio_profiler  # type:ignore
except Exception:
    _DLIO_PROFILER_EXIST = False

if _DFTRACER_EXIST:
    from dftracer.logger import (  # type:ignore
        dftracer as PerfTrace,
        dft_fn as Profile,
        DFTRACER_ENABLE as DFTRACER_ENABLE,
    )

elif _DLIO_PROFILER_EXIST:
    from dlio_profiler.logger import fn_interceptor as Profile  # type:ignore
    from dlio_profiler.logger import dlio_logger as PerfTrace  # type:ignore
else:
    from functools import wraps

    class Profile(object):
        def __init__(
            self, cat, name=None, epoch=None, step=None, image_idx=None, image_size=None
        ):
            return

        def log(self, func):
            return func

        def log_init(self, func):
            return func

        def iter(self, func, iter_name="step"):
            return func

        def __enter__(self):
            return

        def __exit__(self, type, value, traceback):
            return

        def update(
            self, epoch=None, step=None, image_idx=None, image_size=None, args={}
        ):
            return

        def flush(self):
            return

        def reset(self):
            return

        def log_static(self, func):
            return

    class dftracer(object):
        def __init__(
            self,
        ):
            self.type = None

        def initialize_log(self, logfile=None, data_dir=None, process_id=-1):
            return

        def get_time(self):
            return

        def enter_event(self):
            return

        def exit_event(self):
            return

        def log_event(self, name, cat, start_time, duration, string_args=None):
            return

        def finalize(self):
            return

    PerfTrace = dftracer()
    DFTRACER_ENABLE = False


def get_logger(
    name: str,
    level: Optional[str] = None,
    rank_zero_only: Optional[bool] = True,
) -> logging.Logger:
    """Returns a `logging.Logger` object.

    If `rank_zero_only` passed, the level will be set to CRITICAL on all
    non-zero ranks (and will be set to `level` on RANK==0).
    """
    logger = logging.getLogger(name)
    logger.setLevel(
        str(level if level is not None else os.environ.get("LOG_LEVEL", "INFO")).upper()
    )
    try:
        rank = torch.distributed.get_rank()
    except:
        rank = int(os.getenv("RANK", 0))
    if rank_zero_only and rank != 0:
        logger.setLevel("CRITICAL")
    return logger


def atomic_np_save(path, array):
    """Write a .npy file atomically.

    Saves to a unique temp path in the same directory, then os.replace()s it
    into place. os.replace is atomic within a filesystem on POSIX, so a
    concurrent reader on another rank sees either the absent/old file or the
    fully-written one -- never a torn one ("EOF: reading magic string" /
    "mmap length is greater than file size"). This closes the build-then-load
    race where one rank builds an index while others np.load it.

    np.save appends ".npy" when the name lacks it, so we save to "<tmp>" and
    replace whichever of "<tmp>"/"<tmp>.npy" it actually produced.
    """
    final = path if str(path).endswith(".npy") else str(path) + ".npy"
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    tmp = f"{final}.tmp.{os.getpid()}.{rank}"
    np.save(tmp, array, allow_pickle=True)
    saved = tmp if os.path.isfile(tmp) else tmp + ".npy"
    os.replace(saved, final)


def is_complete_npy(path):
    """True if `path` is a readable, fully-written .npy file.

    "Complete" means: exists, non-empty, and numpy can parse its header
    (an mmap load validates the magic string + shape without reading the
    whole array). Every filesystem access sits inside the try, so a
    concurrent os.replace swapping the file between checks -- a TOCTOU --
    returns False rather than raising.

    Used both to validate an index cache before treating it as a hit and to
    poll for a file another rank is still writing. Existence alone is not
    enough: a truncated .npy left by an interrupted run reads as a cache hit,
    so no rank rebuilds it and every rank then waits on a file that will
    never be completed.
    """
    target = path if str(path).endswith(".npy") else str(path) + ".npy"
    try:
        if os.path.getsize(target) <= 0:
            return False
        np.load(target, allow_pickle=True, mmap_mode="r")
        return True
    except (ValueError, EOFError, OSError, pickle.UnpicklingError):
        # pickle.UnpicklingError: with allow_pickle=True numpy falls back to
        # pickle for any file lacking the .npy magic string, and that raises
        # UnpicklingError, which is NOT an OSError/ValueError. Without it a
        # junk file would propagate out of what is only a validity check.
        return False


def wait_for_index_files(
    paths,
    timeout=None,
    poll=0.5,
    *,
    local_failed=False,
    local_builds=False,
    propagate_failure=False,
):
    """Block until every path exists and is a fully-written .npy, or raise.

    Used before np.load so a rank that did NOT build the index (cache-hit
    branch, or a different rank than the builder) does not read a file the
    builder is still producing. Polling files -- not a torch.distributed
    collective for the wait itself -- so it is immune to the
    participation-mismatch deadlock that a barrier hits in this
    per-corpus/per-split, data-dependent call path (see the NOTE in
    _build_index_mappings).

    `local_builds` says THIS rank took the build/write path; `local_failed`
    says its writes raised, so `local_failed` implies `local_builds`.

    `propagate_failure` opts into sharing those two flags through ONE
    non-blocking world-group all-reduce. It is OFF by default because the
    all-reduce is only safe where every rank enters this function the same
    number of times. Callers reached a data-dependent number of times --
    `_build_index_mappings` is called per corpus x per split and lazily from
    `BuildCorpusDataset.__getitem__`, so ranks reach it different numbers of
    times -- MUST leave it off; a collective there is a participation
    mismatch and hangs (observed at 744 ranks on the TP=4 80B config).
    Uniform, all-rank call sites may turn it on: the collective is launched
    up front and kept alive for the whole wait -- it is NOT abandoned on a
    timer -- and its only jobs are (a) let every rank fail fast with the real
    cause when every rank that took the build branch failed, and (b) learn
    early that a healthy peer's publish may be on its way. The file poll
    stays the real wait: the collective never blocks the loop, and a file
    that lands always wins. If it errors while in flight, polling continues
    on its own and the outcome degrades to plain poll-until-timeout with no
    failure propagation -- never worse than the naive version.

    With `propagate_failure=False` in a distributed job this is a pure
    file poll: `local_failed`/`local_builds` are ignored, since a single
    rank's failure says nothing about whether a peer will publish.

    The wait therefore ends in exactly one of three ways:

    * every path is complete -> return;
    * the advisory all-reduce reports builds > 0 and failed == builds on
      every rank (so no rank can succeed) -> RuntimeError, raised on all
      ranks alike;
    * `timeout` elapses with no complete file -> RuntimeError if the peer
      status we learned points at a failed builder, else TimeoutError.
    """
    timeout = _INDEX_WAIT_TIMEOUT if timeout is None else timeout
    files = [p if str(p).endswith(".npy") else str(p) + ".npy" for p in paths]

    def complete():
        return all(is_complete_npy(p) for p in files)

    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()

    # Advisory, non-blocking all-reduce: the file poll below is the real
    # wait, so a slow or broken collective never hangs this call. Unlike a
    # timed-out work handle, a live one is never "abandoned": every rank that
    # enters this function posts the same collective over the same world
    # group, so it completes as soon as the slowest participant reaches this
    # same point. The CUDA/XPU kernel is enqueued on the current stream, so
    # peers that are merely slow to finish writing still all-reduce with
    # this launch; only a rank that never reaches the wait would stall it,
    # and that is the mismatch deadlock we are explicitly avoiding by never
    # blocking here.
    flag = None
    work = None
    if propagate_failure and distributed:
        try:
            backend = torch.distributed.get_backend()
            device_type = _collective_device_verified(backend, "the failure-flag all-reduce")
            flag = torch.tensor(
                [int(local_failed), int(local_builds)],
                dtype=torch.int32,
                device=device_type,
            )
            work = torch.distributed.all_reduce(
                flag, op=torch.distributed.ReduceOp.SUM, async_op=True
            )
        except Exception as exc:  # advisory only: fall back to plain polling
            logger.warning(
                "wait_for_index_files: could not start failure-flag all-reduce (%r); "
                "falling back to polling without writer-failure propagation",
                exc,
            )
            flag = None
            work = None

    # monotonic, not time.time: an NTP step must not extend or shorten the wait.
    start = time.monotonic()
    builds = failed = None  # None until the all-reduce completes
    if not distributed:
        # No peers: this rank's build status is the whole picture, so a
        # local failure means nobody can publish and the wait should fail
        # fast (or a successful local build means no propagation is needed).
        failed, builds = int(local_failed), int(local_builds)
    elif not propagate_failure:
        # Pure polling: a local build failure must not abort the wait, since
        # another rank may independently build the same cache entry and
        # publish a complete file.
        builds = failed = None
    while (elapsed := time.monotonic() - start) <= timeout:
        if complete():
            return
        if work is not None:
            try:
                done = work.is_completed()
            except Exception as exc:
                logger.warning(
                    "wait_for_index_files: failure-flag all-reduce failed in flight (%r); "
                    "continuing to poll without it",
                    exc,
                )
                work = None
            else:
                if done:
                    failed, builds = int(flag[0].item()), int(flag[1].item())
                    work = None
        if builds is not None and builds > 0 and failed >= builds:
            # Every rank that tried to build reported failure; no complete
            # file is coming.
            raise RuntimeError(
                "index cache write failed on every rank that attempted it "
                "(typically a permission or disk-space problem with the "
                f"configured --data-cache-path): {files}"
            )
        time.sleep(poll)
    if complete():
        return
    if failed:
        raise RuntimeError(
            "index cache write failed on at least one rank (typically a "
            "permission or disk-space problem with the configured "
            f"--data-cache-path) and no complete cache appeared within "
            f"{timeout:.0f}s: {files}"
        )
    raise TimeoutError(
        f"index file not complete after {timeout:.0f}s: "
        + ", ".join(p for p in files if not is_complete_npy(p))
    )


def current_device_name():
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        return torch.cuda.get_device_name(idx)
    elif torch.xpu.is_available():
        idx = torch.xpu.current_device()
        return torch.xpu.get_device_name(idx)
    else:
        return "cpu"


class GlobalMemoryBuffer:
    """Global buffer to avoid dynamic memory allocations.
    Caller should ensure that buffers of the same name
    are not used concurrently."""

    def __init__(self):
        self.buffer = {}

    def get_tensor(self, tensor_shape, dtype, name):
        required_len = reduce(operator.mul, tensor_shape, 1)
        if (
            self.buffer.get((name, dtype), None) is None
            or self.buffer[(name, dtype)].numel() < required_len
        ):
            self.buffer[(name, dtype)] = torch.empty(
                required_len,
                dtype=dtype,
                device=current_device_name(),
                requires_grad=False,
            )

        return self.buffer[(name, dtype)][0:required_len].view(*tensor_shape)


def ensure_divisibility(numerator, denominator):
    """Ensure that numerator is divisible by the denominator."""
    assert numerator % denominator == 0, "{} is not divisible by {}".format(
        numerator, denominator
    )


def divide(numerator, denominator):
    """Ensure that numerator is divisible by the denominator and return
    the division value."""
    ensure_divisibility(numerator, denominator)
    return numerator // denominator


def get_attr_wrapped_model(model, attr, allow_none=True):
    """Get an attribute from a wrapped model"""
    if isinstance(model, list):
        raise RuntimeError("_get_attr_wrapped_model given a list of models")

    if allow_none:

        def condition(model, attr):
            return not hasattr(model, attr)
    else:

        def condition(model, attr):
            return getattr(model, attr, None) is None

    while condition(model, attr):
        if not hasattr(model, "module"):
            raise RuntimeError(
                f"_get_attr_wrapped_model couldn't find attribute {attr}"
            )

        model = model.module
    return getattr(model, attr)


def _kernel_make_viewless_tensor(inp, requires_grad):
    """Make a viewless tensor.

    View tensors have the undesirable side-affect of retaining a reference
    to the originally-viewed tensor, even after manually setting the '.data'
    field. This method creates a new tensor that links to the old tensor's
    data, without linking the viewed tensor, referenced via the '._base'
    field.
    """
    out = torch.empty(
        (1,),
        dtype=inp.dtype,
        device=inp.device,
        requires_grad=requires_grad,
    )
    out.data = inp.data
    return out


class MakeViewlessTensor(torch.autograd.Function):
    """
    Autograd function to make a viewless tensor.

    This function should be used in cases where the computation graph needs
    to be propagated, but we only want a viewless tensor (e.g.,
    ParallelTransformer's hidden_states). Call this function by passing
    'keep_graph = True' to 'make_viewless_tensor()'.
    """

    @staticmethod
    def forward(ctx, inp, requires_grad):
        return _kernel_make_viewless_tensor(inp, requires_grad)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def make_viewless_tensor(inp, requires_grad, keep_graph):
    """
    Entry-point for creating viewless tensors.

    This method should be used, rather than calling 'MakeViewlessTensor'
    or '_kernel_make_viewless_tensor' directly. This method acts as a
    switch for determining if an autograd function or a regular method
    should be used to create the tensor.
    """

    # return tensor as-is, if not a 'view'
    if inp._base is None:
        return inp

    # create viewless tensor
    if keep_graph:
        return MakeViewlessTensor.apply(inp, requires_grad)
    else:
        return _kernel_make_viewless_tensor(inp, requires_grad)


def assert_viewless_tensor(tensor, extra_msg=None):
    """Assert that a tensor is not a view (i.e., its '._base' field is
    not set)."""
    if isinstance(tensor, list):
        [assert_viewless_tensor(t) for t in tensor]
        return tensor
    if not isinstance(tensor, torch.Tensor):
        return tensor
    assert tensor._base is None, (
        "Ensure tensor._base is None before setting tensor.data or storing "
        "tensor to memory buffer. Otherwise, a memory leak will occur (and "
        "likely accumulate over iterations). %s"
    ) % extra_msg
    return tensor


def safely_set_viewless_tensor_data(tensor, new_data_tensor):
    """Safely set tensor's '.data' field.

    Check first that the tensor is viewless (i.e., '._base' not set). If not,
    raise an exception.
    """
    assert_viewless_tensor(
        tensor,
        extra_msg="FYI, tensor._base has shape %s, and new_data_tensor has shape %s."
        % ("--" if tensor._base is None else tensor._base.shape, new_data_tensor.shape),
    )
    tensor.data = new_data_tensor


def init_method_normal(sigma):
    """Init method based on N(0, sigma)."""

    def init_(tensor):
        return torch.nn.init.normal_(tensor, mean=0.0, std=sigma)

    return init_


def scaled_init_method_normal(sigma, num_layers):
    """Init method based on N(0, sigma/sqrt(2*num_layers)."""
    std = sigma / math.sqrt(2.0 * num_layers)

    def init_(tensor):
        return torch.nn.init.normal_(tensor, mean=0.0, std=std)

    return init_


def print_rank_0(msg):
    import datetime

    if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
        print(f" [INFO][{datetime.datetime.now()}] {msg}", flush=True)


def get_ltor_masks_and_position_ids(
    data,
    eod_token,
    reset_position_ids,
    reset_attention_mask,
    eod_mask_loss,
    skip_mask=False,
):
    """Build masks and position id for left to right model."""

    # Extract batch size and sequence length.
    micro_batch_size, seq_length = data.size()

    # Attention mask (lower triangular).
    if reset_attention_mask:
        att_mask_batch = micro_batch_size
    else:
        att_mask_batch = 1

    attention_mask = None
    if not skip_mask:
        attention_mask = torch.tril(
            torch.ones((att_mask_batch, seq_length, seq_length), device=data.device)
        ).view(att_mask_batch, 1, seq_length, seq_length)

    # Loss mask.
    loss_mask = torch.ones(data.size(), dtype=torch.float, device=data.device)
    if eod_mask_loss:
        loss_mask[data == eod_token] = 0.0

    # Position ids.
    position_ids = torch.arange(seq_length, dtype=torch.long, device=data.device)
    position_ids = position_ids.unsqueeze(0).expand_as(data)
    # We need to clone as the ids will be modifed based on batch index.
    if reset_position_ids:
        position_ids = position_ids.clone()

    if reset_position_ids or reset_attention_mask:
        # Loop through the batches:
        for b in range(micro_batch_size):
            # Find indecies where EOD token is.
            eod_index = position_ids[b, data[b] == eod_token]
            # Detach indecies from positions if going to modify positions.
            if reset_position_ids:
                eod_index = eod_index.clone()

            # Loop through EOD indecies:
            prev_index = 0
            for j in range(eod_index.size()[0]):
                i = eod_index[j]
                # Mask attention loss.
                if (
                    reset_attention_mask
                    and not skip_mask
                    and attention_mask is not None
                ):
                    attention_mask[b, 0, (i + 1) :, : (i + 1)] = 0
                # Reset positions.
                if reset_position_ids:
                    position_ids[b, (i + 1) :] -= i + 1 - prev_index
                    prev_index = i + 1

    # Convert attention mask to binary:
    if not skip_mask:
        assert attention_mask is not None
        attention_mask = attention_mask < 0.5

    return attention_mask, loss_mask, position_ids
