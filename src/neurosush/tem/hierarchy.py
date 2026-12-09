"""Pure helpers for the hierarchical multi-stream TEM.

Equations and constants follow Whittington et al. (2020), PDF pp. 23-24:
the generative memory is a block upper triangular matrix (a connection from
stream f' to stream f is allowed only if f' >= f), the generative attractor
stops early for higher-index streams (stream f runs n - f iterations), and
each stream's place cells are the first p_f of its g_f * compressed units.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def block_mask(sizes: tuple[int, ...]) -> Tensor:
    """Build the block upper triangular generative memory mask.

    Shapes: sizes (n_streams,) -> (sum(sizes), sum(sizes)). Units: dimensionless.
    Entry (i, j) is 1 when the stream of row i receives input from the stream
    of column j, i.e. only if stream_from >= stream_to (2020 PDF p.24).
    """
    if not sizes or any(not isinstance(s, int) or isinstance(s, bool) or s < 1 for s in sizes):
        raise ValueError(f"sizes must contain positive integers, got {sizes}")
    mask = torch.zeros(sum(sizes), sum(sizes))
    for f_to, (row_start, row_stop) in enumerate(stream_slices(sizes)):
        for f_from, (col_start, col_stop) in enumerate(stream_slices(sizes)):
            if f_from >= f_to:
                mask[row_start:row_stop, col_start:col_stop] = 1.0
    return mask


def block_diagonal_mask(sizes: tuple[int, ...]) -> Tensor:
    """Build the block diagonal state-transition mask.

    Shapes: sizes (n_streams,) -> (sum(sizes), sum(sizes)). Units: dimensionless.
    Entry (i, j) is 1 only when i and j are in the same stream, so each stream's
    transition W_a acts on its own g units (2020 PDF p.24).
    """
    if not sizes or any(not isinstance(s, int) or isinstance(s, bool) or s < 1 for s in sizes):
        raise ValueError(f"sizes must contain positive integers, got {sizes}")
    mask = torch.zeros(sum(sizes), sum(sizes))
    for start, stop in stream_slices(sizes):
        mask[start:stop, start:stop] = 1.0
    return mask


def stream_iterations(n_streams: int, stream: int) -> int:
    """Generative attractor iterations for one stream (2020 PDF p.24).

    Stream 0 runs n_streams iterations, stream n_streams - 1 runs 1.
    """
    if not isinstance(n_streams, int) or isinstance(n_streams, bool) or n_streams < 1:
        raise ValueError(f"n_streams must be a positive integer, got {n_streams}")
    if not isinstance(stream, int) or isinstance(stream, bool) or not 0 <= stream < n_streams:
        raise ValueError(f"stream must be in [0, {n_streams}), got {stream}")
    return n_streams - stream


def stream_iterations_all(n_streams: int) -> tuple[int, ...]:
    """Per-stream generative attractor iteration counts, streams 0..n-1."""
    if not isinstance(n_streams, int) or isinstance(n_streams, bool) or n_streams < 1:
        raise ValueError(f"n_streams must be a positive integer, got {n_streams}")
    return tuple(n_streams - f for f in range(n_streams))


def hierarchical_attractor(
    cue: Tensor,
    memory: Tensor,
    sizes: tuple[int, ...],
    *,
    retention: float = 0.8,
    negative_slope: float = 0.01,
    cap: float = 1.0,
) -> Tensor:
    """Run the generative attractor with per-stream early stopping.

    Shapes: cue (..., n), memory (..., n, n), sizes (n_streams,) with
    sum(sizes) == n. Units: dimensionless activations. The step is synchronous
    (2020 PDF p.23): every active stream's drive is computed from the previous
    h, then the active streams are replaced together. A stream that has stopped
    (stream_iterations(n_streams, f) <= r) keeps its current value (p.24).
    """
    if cue.shape[-1] != memory.shape[-1]:
        raise ValueError(f"cue dim {cue.shape[-1]} must match memory dim {memory.shape[-1]}")
    if sum(sizes) != cue.shape[-1]:
        raise ValueError(f"sum(sizes)={sum(sizes)} must match cue dim {cue.shape[-1]}")
    n_streams = len(sizes)
    h = F.leaky_relu(cue.to(memory.dtype).clamp(-cap, cap), negative_slope)
    for r in range(n_streams):
        chunks = []
        for f, (start, stop) in enumerate(stream_slices(sizes)):
            if stream_iterations(n_streams, f) > r:
                h_f = h[..., start:stop]
                drive = retention * h_f + (memory[..., start:stop, :] @ h.unsqueeze(-1)).squeeze(-1)
                chunks.append(F.leaky_relu(drive.clamp(-cap, cap), negative_slope))
            else:
                chunks.append(h[..., start:stop])
        h = torch.cat(chunks, -1)
    return h


def subsample_first(g: Tensor, p: int) -> Tensor:
    """Take the first p units of a stream's g (2020 PDF p.26).

    Shapes: (..., g) -> (..., p). Units: dimensionless activations.
    """
    if p < 1 or p > g.shape[-1]:
        raise ValueError(f"p must be in [1, {g.shape[-1]}], got {p}")
    return g[..., :p]


def bind_subsampled(g: Tensor, x: Tensor, p: int) -> Tensor:
    """Bind the first p g units to the compressed sensory code.

    Shapes: g (..., G), x (..., C) -> (..., p*C). Units: dimensionless.
    """
    return F.leaky_relu(
        (subsample_first(g, p).unsqueeze(-1) * x.unsqueeze(-2)).flatten(-2), 0.01
    ).clamp(max=1)


def stream_slices(sizes: tuple[int, ...]) -> list[tuple[int, int]]:
    """Half-open [start, stop) column ranges of each stream in a concatenation."""
    if not sizes or any(not isinstance(s, int) or isinstance(s, bool) or s < 1 for s in sizes):
        raise ValueError(f"sizes must contain positive integers, got {sizes}")
    slices: list[tuple[int, int]] = []
    start = 0
    for size in sizes:
        slices.append((start, start + size))
        start += size
    return slices
