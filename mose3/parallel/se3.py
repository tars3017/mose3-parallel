"""Per-pixel SE(3) of the query frame relative to every frame, divided among GPUs by pixels.

As `mose3.utils.per_point_se3.fit_per_pixel_se3` (without its optional pixel-distance weight): every query pixel
weights a shared pool of reference pixels by a softmax over the similarity of their rigidity embeddings, and fits
the rigid motion that best maps the weighted reference points from the query frame to each other frame (Horn's
method on the weighted cross-covariance). The weights depend only on the query frame, so the pixels are divided
among the GPUs: each GPU fits its share of the pixels against all frames, after the reference points' tracks of
every frame are shared (a few megabytes).

The fit is an attention: the moments Horn's method needs are softmax(query embeddings . reference embeddings /
temperature) times a value table that holds each reference point's coordinates in the query frame, in every other
frame, and their products (3 + 12 x (frames - 1) columns). Two Triton kernels compute it. The moments kernel forms the
softmax weights on the fly, so the [pixels, references] weight matrix is never stored; the row maxima come from a
first pass over the logits alone, so the wide accumulator is never rescaled, and the references are summed in groups
so that float32 keeps the precision a single running sum over thousands of them would lose. The Horn kernel turns
each pixel and frame's moments into the cross-covariance and Horn's symmetric 4x4 matrix and solves it in registers
by cyclic Jacobi rotations, as `mose3.utils.se3_fit.solve_rotation_horn` does with eigvalsh and eigh: the spectrum
of the matrix for the validity test, then the eigenvectors of the slightly shifted matrix for the rotation.

Reference coordinates are centred on their componentwise median first: the covariance does not depend on the centre,
but the products cancel less, and the median, unlike the mean, is not dragged away from the scene by far background
points. The results equal the original fit up to floating-point rounding and are closer to a float64 fit.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

REFERENCE_GROUP = 512             # references per inner float32 sum of the moments kernel
JACOBI_SWEEPS = 6                 # cyclic Jacobi converges quadratically: six sweeps reach float32 precision at 4x4
EIG_MIN_GAP = 1e-4                # as the original fit: a rotation is valid only if Horn's top eigenvalue is
EIG_JITTER = 1e-6                 # separated by this share of the spectrum; the jitter separates exact ties
NEGLIGIBLE = tl.constexpr(1e-30)  # off-diagonal entries below this are already zero for a Jacobi rotation


@triton.jit
def _row_max_kernel(Q, R, row_max, P, K, scale, D: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + offs_p[:, None] * D + offs_d[None, :], mask=offs_p[:, None] < P, other=0.0)
    m = tl.full([BLOCK_P], float("-inf"), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        r = tl.load(R + offs_k[:, None] * D + offs_d[None, :], mask=offs_k[:, None] < K, other=0.0)
        s = tl.dot(q, tl.trans(r), input_precision="ieee") * scale
        s = tl.where(offs_k[None, :] < K, s, float("-inf"))
        m = tl.maximum(m, tl.max(s, 1))
    tl.store(row_max + offs_p, m, mask=offs_p < P)


@triton.jit
def _moments_kernel(Q, R, V, O, row_max, P, K, M, scale, D: tl.constexpr, BLOCK_P: tl.constexpr,
                    BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr, GROUP: tl.constexpr):
    offs_p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + offs_p[:, None] * D + offs_d[None, :], mask=offs_p[:, None] < P, other=0.0)
    m = tl.load(row_max + offs_p, mask=offs_p < P, other=0.0)
    total = tl.zeros([BLOCK_P], tl.float32)
    acc = tl.zeros([BLOCK_P, BLOCK_M], tl.float32)
    for g0 in range(0, K, GROUP):
        group_total = tl.zeros([BLOCK_P], tl.float32)
        group_acc = tl.zeros([BLOCK_P, BLOCK_M], tl.float32)
        for k1 in range(0, GROUP, BLOCK_K):
            offs_k = g0 + k1 + tl.arange(0, BLOCK_K)
            valid = offs_k < K
            r = tl.load(R + offs_k[:, None] * D + offs_d[None, :], mask=valid[:, None], other=0.0)
            s = tl.dot(q, tl.trans(r), input_precision="ieee") * scale
            p = tl.where(valid[None, :], tl.exp(s - m[:, None]), 0.0)
            group_total += tl.sum(p, 1)
            v = tl.load(V + offs_k[:, None] * M + offs_m[None, :], mask=valid[:, None] & (offs_m[None, :] < M),
                        other=0.0)
            group_acc += tl.dot(p, v, input_precision="ieee")
        acc += group_acc
        total += group_total
    out = acc / total[:, None]
    tl.store(O + offs_p[:, None] * M + offs_m[None, :], out, mask=(offs_p[:, None] < P) & (offs_m[None, :] < M))


def weighted_moments(query, reference, table, scale):
    """Returns softmax(query @ reference.T * scale) @ table without storing the softmax, all in float32.

    Args:
        query: [pixels, D] and reference: [references, D] unit embeddings.
        table: [references, columns] values to average.
    """
    P, D = query.shape
    K, M = table.shape
    row_max = torch.empty(P, device=query.device, dtype=torch.float32)
    _row_max_kernel[(triton.cdiv(P, 64),)](query, reference, row_max, P, K, scale, D=D, BLOCK_P=64, BLOCK_K=64,
                                           num_warps=4)
    out = torch.empty(P, M, device=query.device, dtype=torch.float32)
    block_p, block_k, block_m = 128, 32, 128
    _moments_kernel[(triton.cdiv(P, block_p), triton.cdiv(M, block_m))](
        query, reference, table, out, row_max, P, K, M, scale, D=D, BLOCK_P=block_p, BLOCK_K=block_k, BLOCK_M=block_m,
        GROUP=REFERENCE_GROUP, num_warps=8, num_stages=2)
    return out


@triton.jit
def _horn_matrix(sxx, sxy, sxz, syx, syy, syz, szx, szy, szz):
    """Horn's symmetric 4x4 matrix of a cross-covariance, upper triangle row by row."""
    return (sxx + syy + szz, syz - szy, szx - sxz, sxy - syx,
            sxx - syy - szz, sxy + syx, szx + sxz,
            -sxx + syy - szz, syz + szy,
            -sxx - syy + szz)


@triton.jit
def _jacobi_rotation(app, aqq, apq):
    """Cosine and sine of the rotation that zeroes apq, and the two diagonal entries after it."""
    nonzero = tl.abs(apq) > NEGLIGIBLE
    theta = (aqq - app) / (2.0 * tl.where(nonzero, apq, 1.0))
    t = tl.where(theta >= 0, 1.0, -1.0) / (tl.abs(theta) + tl.sqrt(theta * theta + 1.0))
    t = tl.where(nonzero, t, 0.0)
    c = 1.0 / tl.sqrt(t * t + 1.0)
    return c, t * c, app - t * apq, aqq + t * apq


@triton.jit
def _rotate(x, y, c, s):
    return c * x - s * y, s * x + c * y


@triton.jit
def _rotate_columns(v0p, v0q, v1p, v1q, v2p, v2q, v3p, v3q, c, s):
    v0p, v0q = _rotate(v0p, v0q, c, s)
    v1p, v1q = _rotate(v1p, v1q, c, s)
    v2p, v2q = _rotate(v2p, v2q, c, s)
    v3p, v3q = _rotate(v3p, v3q, c, s)
    return v0p, v0q, v1p, v1q, v2p, v2q, v3p, v3q


@triton.jit
def _jacobi_sweep(a00, a01, a02, a03, a11, a12, a13, a22, a23, a33,
                  v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23, v30, v31, v32, v33,
                  VECTORS: tl.constexpr):
    """One cyclic sweep over the six off-diagonal pairs (p, q) of a symmetric 4x4 matrix a (upper triangle); the
    rotations also apply to columns p and q of the eigenvector matrix v when VECTORS."""
    zero = tl.zeros_like(a00)
    c, s, a00, a11 = _jacobi_rotation(a00, a11, a01)
    a01 = zero
    a02, a12 = _rotate(a02, a12, c, s)
    a03, a13 = _rotate(a03, a13, c, s)
    if VECTORS:
        v00, v01, v10, v11, v20, v21, v30, v31 = _rotate_columns(v00, v01, v10, v11, v20, v21, v30, v31, c, s)
    c, s, a00, a22 = _jacobi_rotation(a00, a22, a02)
    a02 = zero
    a01, a12 = _rotate(a01, a12, c, s)
    a03, a23 = _rotate(a03, a23, c, s)
    if VECTORS:
        v00, v02, v10, v12, v20, v22, v30, v32 = _rotate_columns(v00, v02, v10, v12, v20, v22, v30, v32, c, s)
    c, s, a00, a33 = _jacobi_rotation(a00, a33, a03)
    a03 = zero
    a01, a13 = _rotate(a01, a13, c, s)
    a02, a23 = _rotate(a02, a23, c, s)
    if VECTORS:
        v00, v03, v10, v13, v20, v23, v30, v33 = _rotate_columns(v00, v03, v10, v13, v20, v23, v30, v33, c, s)
    c, s, a11, a22 = _jacobi_rotation(a11, a22, a12)
    a12 = zero
    a01, a02 = _rotate(a01, a02, c, s)
    a13, a23 = _rotate(a13, a23, c, s)
    if VECTORS:
        v01, v02, v11, v12, v21, v22, v31, v32 = _rotate_columns(v01, v02, v11, v12, v21, v22, v31, v32, c, s)
    c, s, a11, a33 = _jacobi_rotation(a11, a33, a13)
    a13 = zero
    a01, a03 = _rotate(a01, a03, c, s)
    a12, a23 = _rotate(a12, a23, c, s)
    if VECTORS:
        v01, v03, v11, v13, v21, v23, v31, v33 = _rotate_columns(v01, v03, v11, v13, v21, v23, v31, v33, c, s)
    c, s, a22, a33 = _jacobi_rotation(a22, a33, a23)
    a23 = zero
    a02, a03 = _rotate(a02, a03, c, s)
    a12, a13 = _rotate(a12, a13, c, s)
    if VECTORS:
        v02, v03, v12, v13, v22, v23, v32, v33 = _rotate_columns(v02, v03, v12, v13, v22, v23, v32, v33, c, s)
    return (a00, a01, a02, a03, a11, a12, a13, a22, a23, a33,
            v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23, v30, v31, v32, v33)


@triton.jit
def _horn_kernel(moments, moments_stride, source_shift, target_shift, quat, trans, ok, count, other_frames,
                 query_idx, eig_min_gap, eig_jitter, SWEEPS: tl.constexpr, BLOCK: tl.constexpr):
    """One (pixel, other frame) pair per lane: moments [pixels, 3 + 12 x other frames] -> quat [frames, pixels, 4],
    trans [frames, pixels, 3], ok [frames, pixels] (uint8); the query frame's entries are left untouched."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count * other_frames
    pixel = index // other_frames
    other = index % other_frames
    zero = tl.zeros([BLOCK], dtype=tl.float32)
    one = zero + 1.0

    row = moments + pixel * moments_stride
    sx = tl.load(row + 0, mask=valid, other=0.0)
    sy = tl.load(row + 1, mask=valid, other=0.0)
    sz = tl.load(row + 2, mask=valid, other=0.0)
    target = row + 3 + 3 * other
    dx = tl.load(target + 0, mask=valid, other=0.0)
    dy = tl.load(target + 1, mask=valid, other=0.0)
    dz = tl.load(target + 2, mask=valid, other=0.0)
    products = row + 3 + 3 * other_frames + 9 * other
    sxx = tl.load(products + 0, mask=valid, other=0.0) - sx * dx
    sxy = tl.load(products + 1, mask=valid, other=0.0) - sx * dy
    sxz = tl.load(products + 2, mask=valid, other=0.0) - sx * dz
    syx = tl.load(products + 3, mask=valid, other=0.0) - sy * dx
    syy = tl.load(products + 4, mask=valid, other=0.0) - sy * dy
    syz = tl.load(products + 5, mask=valid, other=0.0) - sy * dz
    szx = tl.load(products + 6, mask=valid, other=0.0) - sz * dx
    szy = tl.load(products + 7, mask=valid, other=0.0) - sz * dy
    szz = tl.load(products + 8, mask=valid, other=0.0) - sz * dz
    sx += tl.load(source_shift + 0)
    sy += tl.load(source_shift + 1)
    sz += tl.load(source_shift + 2)
    dx += tl.load(target_shift + 3 * other + 0, mask=valid, other=0.0)
    dy += tl.load(target_shift + 3 * other + 1, mask=valid, other=0.0)
    dz += tl.load(target_shift + 3 * other + 2, mask=valid, other=0.0)

    # the spectrum, for the validity test
    a00, a01, a02, a03, a11, a12, a13, a22, a23, a33 = _horn_matrix(sxx, sxy, sxz, syx, syy, syz, szx, szy, szz)
    v00, v01, v02, v03 = one, zero, zero, zero
    v10, v11, v12, v13 = zero, one, zero, zero
    v20, v21, v22, v23 = zero, zero, one, zero
    v30, v31, v32, v33 = zero, zero, zero, one
    for _ in tl.static_range(SWEEPS):
        (a00, a01, a02, a03, a11, a12, a13, a22, a23, a33,
         v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23, v30, v31, v32, v33) = _jacobi_sweep(
            a00, a01, a02, a03, a11, a12, a13, a22, a23, a33,
            v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23, v30, v31, v32, v33, VECTORS=False)
    high01, low01 = tl.maximum(a00, a11), tl.minimum(a00, a11)
    high23, low23 = tl.maximum(a22, a33), tl.minimum(a22, a33)
    largest = tl.maximum(high01, high23)
    second = tl.maximum(tl.minimum(high01, high23), tl.maximum(low01, low23))
    smallest = tl.minimum(low01, low23)
    scale = tl.maximum(tl.maximum(tl.abs(largest), tl.abs(smallest)), 1e-12)
    top_gap_ratio = (largest - second) / scale

    # the eigenvectors of the matrix with its diagonal shifted by (0, 1, 2, 3) x jitter, for the rotation
    a00, a01, a02, a03, a11, a12, a13, a22, a23, a33 = _horn_matrix(sxx, sxy, sxz, syx, syy, syz, szx, szy, szz)
    jitter = eig_jitter * scale
    a11 = a11 + jitter
    a22 = a22 + 2.0 * jitter
    a33 = a33 + 3.0 * jitter
    for _ in tl.static_range(SWEEPS):
        (a00, a01, a02, a03, a11, a12, a13, a22, a23, a33,
         v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23, v30, v31, v32, v33) = _jacobi_sweep(
            a00, a01, a02, a03, a11, a12, a13, a22, a23, a33,
            v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23, v30, v31, v32, v33, VECTORS=True)
    # the column of the largest diagonal entry (ties go to the higher index, as an ascending eigh's last column)
    k = tl.where(a00 > tl.maximum(tl.maximum(a11, a22), a33), 0,
                 tl.where(a11 > tl.maximum(a22, a33), 1, tl.where(a22 > a33, 2, 3)))
    qw = tl.where(k == 0, v00, tl.where(k == 1, v01, tl.where(k == 2, v02, v03)))
    qx = tl.where(k == 0, v10, tl.where(k == 1, v11, tl.where(k == 2, v12, v13)))
    qy = tl.where(k == 0, v20, tl.where(k == 1, v21, tl.where(k == 2, v22, v23)))
    qz = tl.where(k == 0, v30, tl.where(k == 1, v31, tl.where(k == 2, v32, v33)))
    sign = tl.where(qw < 0, -one, one)
    norm = tl.maximum(tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1e-12)
    qw = qw * sign / norm
    qx = qx * sign / norm
    qy = qy * sign / norm
    qz = qz * sign / norm

    r00 = 1 - 2 * (qy * qy + qz * qz)
    r01 = 2 * (qx * qy - qw * qz)
    r02 = 2 * (qx * qz + qw * qy)
    r10 = 2 * (qx * qy + qw * qz)
    r11 = 1 - 2 * (qx * qx + qz * qz)
    r12 = 2 * (qy * qz - qw * qx)
    r20 = 2 * (qx * qz - qw * qy)
    r21 = 2 * (qy * qz + qw * qx)
    r22 = 1 - 2 * (qx * qx + qy * qy)
    tx = dx - (r00 * sx + r01 * sy + r02 * sz)
    ty = dy - (r10 * sx + r11 * sy + r12 * sz)
    tz = dz - (r20 * sx + r21 * sy + r22 * sz)
    finite = ((tl.abs(qw) < float("inf")) & (tl.abs(qx) < float("inf")) & (tl.abs(qy) < float("inf"))
              & (tl.abs(qz) < float("inf")) & (tl.abs(tx) < float("inf")) & (tl.abs(ty) < float("inf"))
              & (tl.abs(tz) < float("inf")))

    frame = tl.where(other >= query_idx, other + 1, other)
    entry = frame * count + pixel
    tl.store(quat + 4 * entry + 0, qw, mask=valid)
    tl.store(quat + 4 * entry + 1, qx, mask=valid)
    tl.store(quat + 4 * entry + 2, qy, mask=valid)
    tl.store(quat + 4 * entry + 3, qz, mask=valid)
    tl.store(trans + 3 * entry + 0, tx, mask=valid)
    tl.store(trans + 3 * entry + 1, ty, mask=valid)
    tl.store(trans + 3 * entry + 2, tz, mask=valid)
    tl.store(ok + entry, (finite & (top_gap_ratio > eig_min_gap)).to(tl.uint8), mask=valid)


class ReferencePool:
    """The reference pixels' coordinates prepared once for every fit of a window: centred on their componentwise
    median, with the products the cross-covariance needs, side by side as one table [references, 3 + 12 x (frames -
    1)]: the coordinates in the query frame, in every other frame, and their products."""

    def __init__(self, embedding, reference_index, reference_tracks, query_idx):
        T, K, _ = reference_tracks.shape
        device = reference_tracks.device
        self.frames, self.query_idx = T, query_idx
        others = torch.cat([torch.arange(query_idx, device=device), torch.arange(query_idx + 1, T, device=device)])
        source = reference_tracks[query_idx]
        target = reference_tracks[others]
        self.source_shift = source.median(0).values.contiguous()
        self.target_shift = target.median(1).values.contiguous()
        source, target = source - self.source_shift, target - self.target_shift[:, None, :]
        products = source[None, :, :, None] * target[:, :, None, :]
        self.table = torch.cat([source, target.permute(1, 0, 2).reshape(K, 3 * (T - 1)),
                                products.permute(1, 0, 2, 3).reshape(K, 9 * (T - 1))], dim=1).contiguous()
        self.embedding = embedding[reference_index].contiguous()


def fit_pixel_rows(embedding, pool, rows, temperature):
    """Fits the SE(3) of query pixels `rows` relative to every frame.

    Args:
        embedding: [pixels, D] unit rigidity embeddings of the query frame.
        pool: the `ReferencePool` of the window.
        rows: slice of the query pixels to fit.

    Returns:
        Quaternions [frames, pixels, 4] (w x y z), translations [frames, pixels, 3] and validity [frames, pixels] for
        the pixels of `rows`; the query frame gets the identity.
    """
    moments = weighted_moments(embedding[rows].contiguous(), pool.embedding, pool.table,
                               1.0 / max(float(temperature), 1e-6))
    return horn_from_moments(moments, pool)


def horn_from_moments(moments, pool):
    """Solves Horn's problem for every pixel and frame from its moments [pixels, 3 + 12 x (frames - 1)] (the layout of
    `pool.table`, averaged with each pixel's weights): quaternions, translations and validity as `fit_pixel_rows`."""
    T, count = pool.frames, moments.shape[0]
    device = moments.device
    quat = torch.zeros(T, count, 4, device=device)
    trans = torch.zeros(T, count, 3, device=device)
    ok = torch.zeros(T, count, device=device, dtype=torch.bool)
    quat[pool.query_idx, :, 0] = 1.0
    ok[pool.query_idx] = True
    pairs_per_program = 128
    _horn_kernel[(triton.cdiv(count * (T - 1), pairs_per_program),)](
        moments, moments.stride(0), pool.source_shift, pool.target_shift, quat, trans, ok.view(torch.uint8), count,
        T - 1, pool.query_idx, EIG_MIN_GAP, EIG_JITTER, SWEEPS=JACOBI_SWEEPS, BLOCK=pairs_per_program)
    return quat, trans, ok


def row_counts(height, split):
    """Image rows of the query frame each GPU of `split` fits, in group-rank order, as evenly as possible."""
    world_size = len(split.frame_counts)
    return [height * (rank + 1) // world_size - height * rank // world_size for rank in range(world_size)]


def pixel_rows(height, width, split):
    """The query pixels this GPU fits: whole image rows (`row_counts`)."""
    counts = row_counts(height, split)
    first = sum(counts[:split.rank])
    return slice(first * width, (first + counts[split.rank]) * width)


def share_reference_tracks(tracks, split, num_reference_points=12000):
    """Picks the reference pixels (as the original fit: the first `num_reference_points` of a random permutation with
    seed 0) and gathers their tracks from the frames of every GPU of `split`.

    Args:
        tracks: [frames held by this GPU, H, W, 3] tracks of the query pixels.

    Returns:
        The reference pixels [references] and their tracks in every frame of the clip [frames, references, 3].
    """
    frames, H, W, _ = tracks.shape
    P = H * W
    generator = torch.Generator(device=tracks.device)
    generator.manual_seed(0)
    reference_index = torch.randperm(P, generator=generator, device=tracks.device)[:min(num_reference_points, P)]
    own = tracks.reshape(frames, P, 3)[:, reference_index].contiguous()
    gathered = [own.new_empty((count, *own.shape[1:])) for count in split.frame_counts]
    dist.all_gather(gathered, own, group=split.group)
    return reference_index, torch.cat(gathered)


def chunk_rows(rows, chunks):
    """Divides `rows` image rows into `chunks` runs of whole rows, as evenly as possible: [(first, count), ...]."""
    bounds = [rows * index // chunks for index in range(chunks + 1)]
    return [(bounds[index], bounds[index + 1] - bounds[index]) for index in range(chunks)
            if bounds[index + 1] > bounds[index]]


def fit_split_se3(reference_index, reference_tracks, query_embedding, query_idx, split, temperature=0.01, chunks=1):
    """Fits per-pixel SE(3) on every GPU of `split` for its share of the query pixels (`pixel_rows`).

    Args:
        reference_index, reference_tracks: from `share_reference_tracks`.
        query_embedding: [H, W, D] rigidity embeddings of the query frame, on every GPU.
        query_idx: index of the query frame in the clip.
        chunks: the share is fitted in this many runs of whole image rows, yielded as each is done.

    Yields:
        For each run: its first image row within this GPU's share, and the quaternions, translations and validity of
        its pixels for every frame (see `fit_pixel_rows`), shaped [frames, rows of the run, W, ...].
    """
    H, W, _ = query_embedding.shape
    embedding = F.normalize(query_embedding.reshape(H * W, -1).float(), dim=-1, eps=1e-6)
    pool = ReferencePool(embedding, reference_index, reference_tracks, query_idx)
    start = pixel_rows(H, W, split).start // W
    for first, count in chunk_rows(row_counts(H, split)[split.rank], chunks):
        quat, trans, ok = fit_pixel_rows(embedding, pool, slice((start + first) * W, (start + first + count) * W),
                                         temperature)
        yield first, quat.view(-1, count, W, 4), trans.view(-1, count, W, 3), ok.view(-1, count, W)
