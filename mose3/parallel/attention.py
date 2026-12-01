"""Attention over all frames of a video whose frames are split across GPUs.

Each GPU holds a contiguous share of the frames. Attention within a frame needs nothing from the other GPUs.
Attention across frames needs the keys and values of every GPU: they travel around the GPUs in a ring while each
GPU attends over the share it already holds, and the partial results are merged with their log-sum-exp. The merge
is exact, so the output equals attention over all keys at once up to floating-point rounding.
"""

import math

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _attend_block(q, k_base, v_base, start, n_keys, stride_kn, stride_vn, offs_n, offs_d, m_i, l_i, acc,
                  MASKED: tl.constexpr):
    """One block of keys of the online softmax (base 2, q already scaled); MASKED for the last, partial block."""
    if MASKED:
        inside = (start + offs_n) < n_keys
        k = tl.load(k_base + (start + offs_n)[None, :] * stride_kn + offs_d[:, None], mask=inside[None, :], other=0.0)
        s = tl.where(inside[None, :], tl.dot(q, k), float("-inf"))
        v = tl.load(v_base + (start + offs_n)[:, None] * stride_vn + offs_d[None, :], mask=inside[:, None], other=0.0)
    else:
        k = tl.load(k_base + (start + offs_n)[None, :] * stride_kn + offs_d[:, None])
        s = tl.dot(q, k)
        v = tl.load(v_base + (start + offs_n)[:, None] * stride_vn + offs_d[None, :])
    m_new = tl.maximum(m_i, tl.max(s, 1))
    p = tl.exp2(s - m_new[:, None])
    alpha = tl.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
    return m_new, l_i, acc


@triton.autotune(
    configs=[triton.Config({"BLOCK_M": block_m, "BLOCK_N": block_n}, num_stages=stages, num_warps=warps)
             for block_m, block_n, stages, warps in ((128, 64, 3, 4), (128, 64, 2, 4), (128, 128, 2, 4),
                                                     (128, 64, 3, 8), (128, 128, 2, 8), (64, 64, 3, 4),
                                                     (64, 128, 2, 4))],
    key=["N_Q", "N_K", "HEAD_DIM"])
@triton.jit
def _attention_kernel(Q, K, V, O, LSE, scale_log2, H, N_Q, N_K,
                      stride_qb, stride_qh, stride_qn, stride_kb, stride_kh, stride_kn,
                      stride_vb, stride_vh, stride_vn, stride_ob, stride_oh, stride_on,
                      HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    batch_head = tl.program_id(1)
    b, h = batch_head // H, batch_head % H
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qn + offs_d[None, :],
                mask=offs_m[:, None] < N_Q, other=0.0)
    q = (q.to(tl.float32) * scale_log2).to(Q.dtype.element_ty)    # the scale once, not on every score
    k_base = K + b * stride_kb + h * stride_kh
    v_base = V + b * stride_vb + h * stride_vh
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    full = N_K // BLOCK_N * BLOCK_N
    for start in range(0, full, BLOCK_N):
        m_i, l_i, acc = _attend_block(q, k_base, v_base, start, N_K, stride_kn, stride_vn, offs_n, offs_d, m_i, l_i,
                                      acc, MASKED=False)
    if full < N_K:
        m_i, l_i, acc = _attend_block(q, k_base, v_base, full, N_K, stride_kn, stride_vn, offs_n, offs_d, m_i, l_i,
                                      acc, MASKED=True)
    tl.store(O + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_on + offs_d[None, :],
             (acc / l_i[:, None]).to(O.dtype.element_ty), mask=offs_m[:, None] < N_Q)
    tl.store(LSE + batch_head * N_Q + offs_m, (m_i + tl.log2(l_i)) * 0.6931471805599453, mask=offs_m < N_Q)


def attention_with_logsumexp(q, k, v):
    """Returns the attention output and the log-sum-exp of each query's scores (float32, natural log).

    Half-precision inputs whose head size is a power of two from 16 to 128 use a FlashAttention-2-style Triton
    kernel (faster than PyTorch's flash kernel for these long calls); it folds the softmax scale into the
    queries once, which rounds q * scale to the queries' precision (as computing q in that precision does). Other
    inputs use PyTorch's kernels.
    """
    B, H, N_Q, D = q.shape
    if (q.dtype in (torch.float16, torch.bfloat16) and D in (16, 32, 64, 128)
            and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1):
        out = torch.empty((B, H, N_Q, D), device=q.device, dtype=q.dtype)
        lse = torch.empty((B, H, N_Q), device=q.device, dtype=torch.float32)
        grid = lambda meta: (triton.cdiv(N_Q, meta["BLOCK_M"]), B * H)
        _attention_kernel[grid](q, k, v, out, lse, D ** -0.5 / math.log(2), H, N_Q, k.shape[2],
                                q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                                v.stride(0), v.stride(1), v.stride(2), out.stride(0), out.stride(1), out.stride(2),
                                HEAD_DIM=D)
        return out, lse
    if q.dtype in (torch.float16, torch.bfloat16):
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)[:2]
    else:
        out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, k, v, attn_bias=None, compute_log_sumexp=True)[:2]
    return out, lse[..., :q.shape[2]]


@triton.jit
def _merge_kernel(a_ptr, a_lse_ptr, b_ptr, b_lse_ptr, out_ptr, out_lse_ptr, tokens,
                  a_head_stride, a_token_stride, a_lse_stride, b_head_stride, b_token_stride, b_lse_stride,
                  out_head_stride, out_token_stride, HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = rows < tokens
    cols = tl.arange(0, HEAD_DIM)
    lse_a = tl.load(a_lse_ptr + head * a_lse_stride + rows, mask=inside, other=0.0)
    lse_b = tl.load(b_lse_ptr + head * b_lse_stride + rows, mask=inside, other=0.0)
    top = tl.maximum(lse_a, lse_b)
    weight_a = tl.exp(lse_a - top)
    weight_b = tl.exp(lse_b - top)
    total = weight_a + weight_b
    a = tl.load(a_ptr + head * a_head_stride + rows[:, None] * a_token_stride + cols[None, :], mask=inside[:, None])
    b = tl.load(b_ptr + head * b_head_stride + rows[:, None] * b_token_stride + cols[None, :], mask=inside[:, None])
    merged = (a.to(tl.float32) * weight_a[:, None] + b.to(tl.float32) * weight_b[:, None]) / total[:, None]
    tl.store(out_ptr + head * out_head_stride + rows[:, None] * out_token_stride + cols[None, :],
             merged.to(out_ptr.dtype.element_ty), mask=inside[:, None])
    tl.store(out_lse_ptr + head * tokens + rows, top + tl.log(total), mask=inside)


def merge_attention(out, lse, part_out, part_lse, dtype):
    """Merges attention outputs over two disjoint sets of keys into the output over their union, in one pass.

    Args:
        out, part_out: [1, heads, tokens, head dim] outputs over the two key sets; the last dimension contiguous.
        lse, part_lse: [1, heads, tokens] log-sum-exp of each query's scores over the same key sets.
        dtype: dtype of the merged output.

    Returns:
        The merged output [1, heads, tokens, head dim] and its log-sum-exp [1, heads, tokens] (float32).
    """
    _, heads, tokens, head_dim = out.shape
    merged = torch.empty((1, heads, tokens, head_dim), device=out.device, dtype=dtype)
    merged_lse = torch.empty((1, heads, tokens), device=out.device, dtype=torch.float32)
    block = 64
    _merge_kernel[(triton.cdiv(tokens, block), heads)](
        out, lse, part_out, part_lse, merged, merged_lse, tokens,
        out.stride(1), out.stride(2), lse.stride(1), part_out.stride(1), part_out.stride(2), part_lse.stride(1),
        merged.stride(1), merged.stride(2), HEAD_DIM=head_dim, BLOCK=block)
    return merged, merged_lse


def ring_attention(q, k, v, group, frame_counts):
    """Attends the queries of this GPU's frames over the keys and values of the frames of every GPU in `group`.

    Args:
        q, k, v: [1, heads, tokens, head dim] for the frames of this GPU.
        group: the process group the frames are split across.
        frame_counts: number of frames held by each GPU, in group-rank order.

    Returns:
        The attention output, shaped and typed like `q`.
    """
    world_size, rank = dist.get_world_size(group), dist.get_rank(group)
    keys_per_frame = k.shape[2] // frame_counts[rank]
    send_to = dist.get_global_rank(group, (rank + 1) % world_size)
    receive_from = dist.get_global_rank(group, (rank - 1) % world_size)

    def pass_on(keys_and_values, step):
        owner = (rank - step - 1) % world_size
        shape = (*k.shape[:2], keys_per_frame * frame_counts[owner], k.shape[3])
        incoming = [k.new_empty(shape), v.new_empty(shape)]
        operations = [dist.P2POp(dist.isend, tensor, send_to, group) for tensor in keys_and_values]
        operations += [dist.P2POp(dist.irecv, tensor, receive_from, group) for tensor in incoming]
        return incoming, dist.batch_isend_irecv(operations)

    if world_size > 1:
        incoming, requests = pass_on([k.contiguous(), v.contiguous()], 0)
    out, lse = attention_with_logsumexp(q, k, v)            # this GPU's keys, while the others' keys travel
    for step in range(1, world_size):
        for request in requests:
            request.wait()
        keys_and_values = incoming
        if step + 1 < world_size:                                # forward it while attending over it
            incoming, requests = pass_on(keys_and_values, step)
        part_out, part_lse = attention_with_logsumexp(q, keys_and_values[0], keys_and_values[1])
        out, lse = merge_attention(out, lse, part_out, part_lse, q.dtype if step + 1 == world_size else torch.float32)
    return out.to(q.dtype)
