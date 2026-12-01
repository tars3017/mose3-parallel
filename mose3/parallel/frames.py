"""MoSE3 on several GPUs, with the frames of a clip split across them.

GPU r of a process group holds a contiguous share of the frames and its own copy of the model, and runs the
model's own forward pass on them. Two steps of the model look at all frames: attention across frames (computed with
`ring_attention`) and the focal-length fit (its sums are added over the GPUs). Every other step works on one frame
at a time. The first frame's camera pose is then shared, so that each GPU expresses its tracks in the first camera's
coordinates. The per-pixel SE(3) fit compares the query frame with every frame; it is divided by pixels instead
(`mose3.parallel.se3`), so the query frame's rigidity embedding is shared too. The outputs equal those of one GPU up
to floating-point rounding.
"""

import contextlib
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .attention import ring_attention
from .se3 import fit_split_se3, row_counts, share_reference_tracks

# The SE(3) outputs are divided among the GPUs by image rows, the focal length is the same on every GPU, the other
# outputs are divided by frames.
SE3_KEYS = ("se3_quat", "se3_trans", "se3_ok")
SHARED_KEYS = ("track_focal",)


@dataclass
class FrameSplit:
    """How the frames of a clip are divided among the GPUs of a process group.

    Attributes:
        frame_counts: number of frames held by each GPU, in group-rank order; GPU r holds the frames that follow
            those of GPU r - 1.
        group: the process group (the default group when None).
    """

    frame_counts: list
    group: dist.ProcessGroup = None

    def __post_init__(self):
        if self.group is None:
            self.group = dist.group.WORLD
        if len(self.frame_counts) != dist.get_world_size(self.group):
            raise ValueError(f"{len(self.frame_counts)} frame counts for {dist.get_world_size(self.group)} GPUs")

    @classmethod
    def even(cls, num_frames, group=None):
        """Splits `num_frames` frames as evenly as possible; the first GPUs take one more when it does not divide."""
        world_size = dist.get_world_size(group)
        base, extra = divmod(num_frames, world_size)
        return cls([base + (rank < extra) for rank in range(world_size)], group)

    @property
    def rank(self):
        return dist.get_rank(self.group)

    @property
    def frames(self):
        """The frames held by this GPU, as a range of indices into the clip."""
        first = sum(self.frame_counts[:self.rank])
        return range(first, first + self.frame_counts[self.rank])

    def global_rank(self, group_rank):
        return dist.get_global_rank(self.group, group_rank)

    def owner(self, frame):
        """Returns the global rank of the GPU that holds `frame`."""
        for group_rank, count in enumerate(self.frame_counts):
            if frame < count:
                return self.global_rank(group_rank)
            frame -= count
        raise IndexError("frame index beyond the clip")


# The split in use while the model runs (`frames_split_across_gpus`). The two steps that talk to the other GPUs read
# it: they are custom operators, which take tensors and numbers only. A compiled model keeps each call to them as one
# node of its graph instead of breaking the graph there, so whole regions of the model (even the whole decoder)
# compile as one. Every GPU must issue them in the same order; `compile_model` keeps compiled graphs in program order.
_active_split = None


@torch.library.custom_op("mose3::attention_over_all_gpus", mutates_args=())
def _attention_operator(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return ring_attention(q, k, v, _active_split.group, _active_split.frame_counts).contiguous()


@_attention_operator.register_fake
def _(q, k, v):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def _attention_over_all_gpus(q, k, v, half_dtypes):
    """The attention of the model's layers that attend across frames, over the frames of every GPU. It runs in q's
    dtype, so `half_dtypes` (the model's choice of kernel for one GPU) does not apply."""
    return _attention_operator(q, k, v)


@torch.library.custom_op("mose3::sum_over_all_gpus", mutates_args=())
def _sum_over_all_gpus(sums: torch.Tensor) -> torch.Tensor:
    total = sums.clone()
    dist.all_reduce(total, group=_active_split.group)
    return total


@_sum_over_all_gpus.register_fake
def _(sums):
    return torch.empty_like(sums)


@contextlib.contextmanager
def frames_split_across_gpus(model, split):
    """Makes the model's steps that look at all frames include the frames held by the other GPUs of `split`: its
    layers that attend across frames (`MoSE3.cross_frame_attention_layers`) attend over the frames of every GPU, and
    the sums of its focal-length fit are added over the GPUs. Restores the model on exit.

    `model` is the MoSE3 module itself (`compile_model` compiles it in place), not a wrapper of it: the settings are
    instance attributes of the model and of its attention layers. One split at a time."""
    global _active_split
    if min(split.frame_counts) < 1:
        raise ValueError(f"every GPU needs at least one frame, got {split.frame_counts}")
    layers = model.cross_frame_attention_layers()
    _active_split = split
    try:
        for layer in layers:
            layer.attend = _attention_over_all_gpus
        model.sum_over_frames = _sum_over_all_gpus
        yield
    finally:
        # removing the instance attributes brings back the class defaults (attention on this GPU's keys, no sums)
        for layer in layers:
            layer.__dict__.pop("attend", None)
        model.__dict__.pop("sum_over_frames", None)
        _active_split = None


@torch.inference_mode()
def run_split_clip(model, images, query_idx, split, num_reference_points=12000, temperature=0.01,
                   rigidity_of_all_frames=False):
    """Runs MoSE3 and the per-pixel SE(3) fit on this GPU's frames of a clip split across GPUs.

    Args:
        model: MoSE3 on this GPU.
        images: [frames held by this GPU, 3, H, W] RGB in [0, 1], on this GPU.
        query_idx: the query frame, as an index into the whole clip.
        split: how the clip's frames are divided among the GPUs.
        num_reference_points, temperature: settings of the SE(3) fit, as in inference.py.
        rigidity_of_all_frames: also return every frame's rigidity embedding (the fit needs only the query frame's).

    Returns:
        A dict of tensors on this GPU. For its n frames: `tracks` [n, H, W, 3] in the first frame's camera
        coordinates, `visibility` [n, H, W] logits, `camera_poses` [n, 4, 4] camera-to-world in the same coordinates,
        and `rigidity_emb` [n, H, W, D] if asked for. For every frame of the clip and its h image rows
        (`mose3.parallel.se3.pixel_rows`): `se3_quat` [N, h, W, 4], `se3_trans` [N, h, W, 3], `se3_ok` [N, h, W].
        `track_focal` [2]: the fitted (fx, fy) in pixels.
    """
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = model.encode(images)
    return run_split_encoded(model, tokens, images.shape[-2:], query_idx, split, num_reference_points, temperature,
                             rigidity_of_all_frames=rigidity_of_all_frames)


@torch.inference_mode()
def run_split_encoded(model, tokens, image_size, query_idx, split, num_reference_points=12000, temperature=0.01,
                      before_fit=None, fit_chunks=1, after_chunk=None, rigidity_of_all_frames=False):
    """Same as `run_split_clip`, starting from the tokens of this GPU's frames.

    Args:
        tokens: [frames held by this GPU, tokens, channels] from `model.encode`.
        image_size: (H, W) of the frames.
        before_fit: optional function called with the outputs known before the SE(3) fit starts (the dict this
            function returns, without the SE(3) outputs), for example to start copying them elsewhere while the
            fit runs; every exchange between the GPUs that the fit needs is queued before it.
        fit_chunks, after_chunk: with `after_chunk`, the SE(3) fit runs in `fit_chunks` runs of image rows, each
            handed to after_chunk(first row within this GPU's rows, quat, trans, ok) as soon as it is done, and the
            SE(3) outputs are not returned.
    """
    H, W = image_size
    if not 0 <= query_idx < sum(split.frame_counts):
        raise ValueError(f"query frame {query_idx} outside the clip's {sum(split.frame_counts)} frames")
    if tokens.shape[0] != split.frame_counts[split.rank]:
        raise ValueError(f"tokens of {tokens.shape[0]} frames for a share of {split.frame_counts[split.rank]}")
    frames = split.frames
    local_query = query_idx - frames.start if query_idx in frames else None
    # the SE(3) fit uses only the query frame's rigidity embedding
    if rigidity_of_all_frames:
        rigidity_frames = None
    else:
        rigidity_frames = [] if local_query is None else [local_query]
    with frames_split_across_gpus(model, split), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.forward_encoded(tokens, len(frames), H, W, local_query, rigidity_frames)

    # tracks in the first frame's camera coordinates, as inference.py writes them
    poses = out["camera_poses"][0].float()
    first_pose = poses[0].clone()
    dist.broadcast(first_pose, src=split.owner(0), group=split.group)
    poses = torch.linalg.inv_ex(first_pose).inverse[None] @ poses      # inv_ex: no wait for an error check
    tracks = torch.einsum("tij,thwj->thwi", poses[:, :3, :3], out["tracks_local"][0].float())
    tracks = tracks + poses[:, None, None, :3, 3]

    if local_query is not None:
        query_embedding = out["rigidity_emb"][0, local_query if rigidity_of_all_frames else 0].float().contiguous()
    else:
        embedding_dim = model.rigid_head.proj.out_features // model.rigid_head.patch_size ** 2
        query_embedding = torch.empty((H, W, embedding_dim), device=tracks.device)
    dist.broadcast(query_embedding, src=split.owner(query_idx), group=split.group)
    visibility = out["visibility_logits"][0].float()
    reference_index, reference_tracks = share_reference_tracks(tracks, split, num_reference_points)
    outputs = {"tracks": tracks, "visibility": visibility, "camera_poses": poses,
               "track_focal": out["track_focal"][0].float()}
    if rigidity_of_all_frames:
        outputs["rigidity_emb"] = out["rigidity_emb"][0].float()
    if before_fit is not None:
        before_fit(outputs)
    parts = fit_split_se3(reference_index, reference_tracks, query_embedding, query_idx, split, temperature,
                          fit_chunks if after_chunk is not None else 1)
    if after_chunk is not None:
        for part in parts:
            after_chunk(*part)
        return outputs
    _, quat, trans, ok = next(parts)                                  # every frame, this GPU's image rows
    return {**outputs, "se3_quat": quat, "se3_trans": trans, "se3_ok": ok}


def _wire_dtype(tensor):
    return torch.uint8 if tensor.dtype == torch.bool else tensor.dtype


def send_to_first_gpu(tensors, split):
    """Sends `tensors` to group rank 0 (booleans as bytes); returns the requests."""
    # Batched point-to-point calls: with PyTorch 2.6 and NCCL 2.21, a blocking send/recv followed by a collective
    # crashes the process.
    return dist.batch_isend_irecv([dist.P2POp(dist.isend, tensor.to(_wire_dtype(tensor)).contiguous(),
                                              split.global_rank(0), split.group) for tensor in tensors])


def receive_on_first_gpu(tensors, split, counts, dim):
    """Posts, on group rank 0, the receives matching `send_to_first_gpu` on every other GPU.

    Args:
        tensors: this GPU's tensors; the others send tensors laid out alike, with `counts[r]` entries along `dim`
            for group rank r.

    Returns:
        The requests and, per other GPU, its received tensors (booleans as bytes).
    """
    received = []
    for count in counts[1:]:
        buffers = []
        for tensor in tensors:
            shape = list(tensor.shape)
            shape[dim] = count
            buffers.append(torch.empty(shape, device=tensor.device, dtype=_wire_dtype(tensor)))
        received.append(buffers)
    operations = [dist.P2POp(dist.irecv, buffer, split.global_rank(group_rank), split.group)
                  for group_rank, buffers in enumerate(received, start=1) for buffer in buffers]
    return (dist.batch_isend_irecv(operations) if operations else []), received


def gather_on_first_gpu(outputs, split):
    """Collects every GPU's outputs of `run_split_clip` on group rank 0: the per-frame ones in frame order, the SE(3)
    outputs in image-row order, the focal length as it is. Returns None on the other GPUs."""
    by_frame = [key for key in outputs if key not in SE3_KEYS + SHARED_KEYS]
    by_row = [key for key in outputs if key in SE3_KEYS]
    if split.rank != 0:
        for request in send_to_first_gpu([outputs[key] for key in by_frame + by_row], split):
            request.wait()
        return None
    height = outputs["tracks"].shape[1]
    frame_requests, frame_parts = receive_on_first_gpu([outputs[key] for key in by_frame], split,
                                                       split.frame_counts, 0)
    row_requests, row_parts = receive_on_first_gpu([outputs[key] for key in by_row], split,
                                                   row_counts(height, split), 1)
    for request in frame_requests + row_requests:
        request.wait()
    gathered = {key: outputs[key] for key in SHARED_KEYS if key in outputs}
    for index, key in enumerate(by_frame):
        gathered[key] = torch.cat([outputs[key]] + [part[index].to(outputs[key].dtype) for part in frame_parts])
    for index, key in enumerate(by_row):
        gathered[key] = torch.cat([outputs[key]] + [part[index].to(outputs[key].dtype) for part in row_parts], dim=1)
    return gathered
