"""Process-group setup for runs launched with torchrun (one process per GPU)."""

import datetime
import os

import torch
import torch.distributed as dist


def init_distributed(timeout_minutes=60):
    """Joins the torchrun process group and returns this process's GPU.

    NCCL runs its transfers on high-priority CUDA streams. Otherwise a transfer started next to a large attention
    kernel waits until that kernel has filled the GPU and finished, and the next attention waits for the transfer.
    The timeout is long because compiling (torch.compile) can keep one GPU busy for minutes while the others wait in
    an exchange.
    """
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    options = dist.ProcessGroupNCCL.Options()
    options.is_high_priority_stream = True
    dist.init_process_group("nccl", device_id=device, pg_options=options,
                            timeout=datetime.timedelta(minutes=timeout_minutes))
    return device
