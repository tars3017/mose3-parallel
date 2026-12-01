"""MoSE3 on a sliding window of video frames split across GPUs.

Every new frame shifts the window by one: the oldest frame leaves and the new frame becomes the query. The window
is recomputed exactly each time, except for `model.encode` (the image encoder and the first decoder layer): it sees
one frame at a time, so a frame's tokens do not change while the frame stays in the window. They are kept, and move
with their frame from one GPU to the previous one as the window slides; only the newest frame is encoded.
"""

import torch
import torch.distributed as dist

from .frames import (SE3_KEYS, SHARED_KEYS, FrameSplit, gather_on_first_gpu, receive_on_first_gpu, row_counts,
                     run_split_encoded, send_to_first_gpu)
from .se3 import chunk_rows


def to_images(frames_u8, device):
    """Converts uint8 frames [n, H, W, 3] to RGB [n, 3, H, W] in [0, 1] on `device`."""
    return frames_u8.to(device).permute(0, 3, 1, 2).float() / 255.0


class SplitStream:
    """Runs MoSE3 on a sliding window whose frames are split across the GPUs of a process group.

    Every process calls `start` once and then `push` for every new frame, with the same frames. Each call returns the
    outputs for the whole window on group rank 0 (as `run_split_clip`, gathered: [frames, ...] per frame, the SE(3)
    outputs [frames, H, W, ...], `track_focal` [2]) and None on the other GPUs. `frame_counts` sets how many frames each
    GPU holds (an even split when None), for GPUs of unequal speed; `num_reference_points` and `temperature` are the
    SE(3) fit's settings, as in inference.py; `rigidity_of_all_frames` adds every frame's rigidity embedding.

    With `host_outputs`, group rank 0 returns the outputs in pinned host memory: tracks and visibility are copied there
    while the SE(3) fit still runs, and the fit runs in `fit_chunks` runs of image rows whose results are copied there
    (or sent to rank 0, which queues their receives before its own fit) as each is done; the default of 4 runs is
    enough for the copies to hide behind the fit while each run still fills the GPU. Two sets of host buffers take
    turns, so returned tensors stay valid until the call after next.
    """

    def __init__(self, model, group=None, frame_counts=None, host_outputs=False, num_reference_points=12000,
                 temperature=0.01, fit_chunks=4, rigidity_of_all_frames=False):
        self.model = model
        self.group = group
        self.frame_counts = frame_counts
        self.fit_settings = (num_reference_points, temperature)
        if fit_chunks < 1:
            raise ValueError("fit_chunks must be at least 1")
        self.fit_chunks = fit_chunks
        self.rigidity_of_all_frames = rigidity_of_all_frames
        self.device = next(model.parameters()).device
        self.host_outputs = host_outputs
        self.copy_stream = torch.cuda.Stream(device=self.device) if host_outputs else None
        self.host_sets, self.host_turn = [{}, {}], 0

    @torch.inference_mode()
    def start(self, frames_u8, query_idx=None):
        """Fills the window with frames [frames, H, W, 3] uint8 and returns its outputs, for query frame `query_idx`
        (the newest when None; later pushes always use the newest). A single clip is one `start`."""
        if self.frame_counts is None:
            self.split = FrameSplit.even(frames_u8.shape[0], self.group)
        else:
            self.split = FrameSplit(list(self.frame_counts), self.group)
            if sum(self.frame_counts) != frames_u8.shape[0]:
                raise ValueError(f"frame counts {self.frame_counts} for {frames_u8.shape[0]} frames")
        self.image_size = frames_u8.shape[1:3]
        own = frames_u8[self.split.frames.start:self.split.frames.stop]
        self.tokens = self._encode(own)
        return self._run(frames_u8.shape[0] - 1 if query_idx is None else query_idx)

    @torch.inference_mode()
    def push(self, frame_u8):
        """Adds frame [H, W, 3] uint8 as the newest frame, drops the oldest one and returns the window's outputs."""
        rank, last = self.split.rank, len(self.split.frame_counts) - 1
        requests, incoming = [], None
        if rank > 0:
            requests.append(dist.P2POp(dist.isend, self.tokens[0].contiguous(), self.split.global_rank(rank - 1),
                                       self.split.group))
        if rank < last:
            incoming = torch.empty_like(self.tokens[:1])
            requests.append(dist.P2POp(dist.irecv, incoming, self.split.global_rank(rank + 1), self.split.group))
        for request in dist.batch_isend_irecv(requests) if requests else []:
            request.wait()
        newest = self._encode(frame_u8[None]) if rank == last else incoming
        self.tokens = torch.cat([self.tokens[1:], newest])
        return self._run(sum(self.split.frame_counts) - 1)

    def _encode(self, frames_u8):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model.encode(to_images(frames_u8, self.device))

    def _run(self, query_idx):
        if not self.host_outputs:
            outputs = run_split_encoded(self.model, self.tokens, self.image_size, query_idx, self.split,
                                        *self.fit_settings, rigidity_of_all_frames=self.rigidity_of_all_frames)
            return gather_on_first_gpu(outputs, self.split)
        self.host_turn = 1 - self.host_turn
        host = self.host_sets[self.host_turn]
        rank = self.split.rank
        first_row = sum(row_counts(self.image_size[0], self.split)[:rank])
        sends, row_receives = [], []

        def before_fit(outputs):
            per_frame = {key: value for key, value in outputs.items() if key not in SHARED_KEYS}
            sends.extend(self._copy_frames_out(host, per_frame))
            if rank == 0:
                row_receives.extend(self._receive_rows(outputs["tracks"].device))
                compute_stream = torch.cuda.current_stream(self.device)
                with torch.cuda.stream(self.copy_stream):           # the focal length: the same on every GPU
                    self.copy_stream.wait_stream(compute_stream)
                    for key in SHARED_KEYS:
                        outputs[key].record_stream(self.copy_stream)
                        self._host_buffer(host, key, outputs[key].shape, outputs[key].dtype).copy_(
                            outputs[key], non_blocking=True)

        def after_chunk(first, quat, trans, ok):
            if rank != 0:
                sends.extend(send_to_first_gpu([quat, trans, ok], self.split))
            else:
                self._copy_rows_to_host(host, first_row + first, [quat, trans, ok])

        run_split_encoded(self.model, self.tokens, self.image_size, query_idx, self.split, *self.fit_settings,
                          before_fit=before_fit, fit_chunks=self.fit_chunks, after_chunk=after_chunk,
                          rigidity_of_all_frames=self.rigidity_of_all_frames)
        if rank != 0:
            for request in sends:
                request.wait()
            return None
        for requests, first, buffers in row_receives:
            self._copy_rows_to_host(host, first, buffers, requests)
        self.copy_stream.synchronize()
        return dict(host)

    def _host_buffer(self, host, key, shape, dtype):
        if key not in host or host[key].shape != shape:
            host[key] = torch.empty(shape, dtype=dtype, pin_memory=True)
        return host[key]

    def _copy_frames_out(self, host, tensors):
        """Moves every GPU's per-frame `tensors` into the host buffers of group rank 0, in frame order.

        The other GPUs send theirs to rank 0; rank 0 copies its own and the received ones on its copy stream. Returns
        the requests the caller still has to wait for (the other GPUs' sends).
        """
        split = self.split
        if split.rank != 0:
            return send_to_first_gpu(list(tensors.values()), split)
        window = sum(split.frame_counts)
        for key, value in tensors.items():
            self._host_buffer(host, key, (window, *value.shape[1:]), value.dtype)
        requests, received = receive_on_first_gpu(list(tensors.values()), split, split.frame_counts, 0)
        compute_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_stream(compute_stream)
            first = 0
            for part_index, part in enumerate([list(tensors.values())] + received):
                if part_index == 1:
                    for request in requests:                  # the copy stream waits for the other GPUs' parts
                        request.wait()
                count = part[0].shape[0]
                for key, value in zip(tensors, part):
                    value.record_stream(self.copy_stream)     # freed after return: not reused before this copy
                    host[key][first:first + count].copy_(value, non_blocking=True)
                first += count
        return []

    def _receive_rows(self, device):
        """Posts, on group rank 0, the receives of the other GPUs' runs of SE(3) rows (validity as bytes), one batch per
        run so each can be used as soon as it arrives; returns [(requests, first image row, buffers), ...]."""
        H, W = self.image_size
        window = sum(self.split.frame_counts)
        counts = row_counts(H, self.split)
        posted = []
        for group_rank in range(1, len(counts)):
            for first, rows in chunk_rows(counts[group_rank], self.fit_chunks):
                buffers = [torch.empty((window, rows, W, 4), device=device),
                           torch.empty((window, rows, W, 3), device=device),
                           torch.empty((window, rows, W), device=device, dtype=torch.uint8)]
                requests = dist.batch_isend_irecv([dist.P2POp(dist.irecv, buffer, self.split.global_rank(group_rank),
                                                              self.split.group) for buffer in buffers])
                posted.append((requests, sum(counts[:group_rank]) + first, buffers))
        return posted

    def _copy_rows_to_host(self, host, first, tensors, requests=()):
        """Copies image rows [first, first + rows) of the SE(3) outputs (every frame) into rank 0's host buffers on the
        copy stream, frame by frame, once the compute stream (and `requests`) have produced them."""
        H, W = self.image_size
        window = tensors[0].shape[0]
        compute_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_stream(compute_stream)
            for request in requests:
                request.wait()
            for key, value in zip(SE3_KEYS, tensors):
                target = self._host_buffer(host, key, (window, H, W, *value.shape[3:]),
                                           torch.bool if key == "se3_ok" else value.dtype)
                value.record_stream(self.copy_stream)
                if target.dtype == torch.bool:                # validity: the same bytes either way
                    target, value = target.view(torch.uint8), value.view(torch.uint8)
                rows = value.shape[1]
                for frame in range(window):
                    target[frame, first:first + rows].copy_(value[frame], non_blocking=True)
