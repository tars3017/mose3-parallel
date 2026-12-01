"""MoSE3 on a sliding window of video frames split across GPUs.

Every new frame shifts the window by one: the oldest frame leaves and the new frame becomes the query. The window
is recomputed exactly each time, except for `model.encode` (the image encoder and the first decoder layer): it sees
one frame at a time, so a frame's tokens do not change while the frame stays in the window. They are kept, and move
with their frame from one GPU to the previous one as the window slides; only the newest frame is encoded.
"""

import torch
import torch.distributed as dist

from .frames import FrameSplit, gather_on_first_gpu, run_split_encoded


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
    """

    def __init__(self, model, group=None, frame_counts=None, num_reference_points=12000, temperature=0.01,
                 rigidity_of_all_frames=False):
        self.model = model
        self.group = group
        self.frame_counts = frame_counts
        self.fit_settings = (num_reference_points, temperature)
        self.rigidity_of_all_frames = rigidity_of_all_frames
        self.device = next(model.parameters()).device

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
        outputs = run_split_encoded(self.model, self.tokens, self.image_size, query_idx, self.split,
                                    *self.fit_settings, rigidity_of_all_frames=self.rigidity_of_all_frames)
        return gather_on_first_gpu(outputs, self.split)
