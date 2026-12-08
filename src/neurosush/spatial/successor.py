"""Successor representation: closed-form and TD value over a transition matrix.

The successor representation (Dayan 1993; Stachenfeld, Botvinick and Gershman 2017)
maps a state to the expected discounted occupancy of every other state. For a
transition matrix ``transition`` (``transition[i, j]`` is the probability of going from
``i`` to ``j`` in one step) and discount ``gamma`` in ``[0, 1)``, the successor matrix is

    matrix = (I - gamma * transition)^-1 = sum_{k=0}^{inf} (gamma * transition)^k

and the value of a reward vector ``r`` is ``matrix @ r``. Expected value iteration
``x <- x + alpha (r + gamma * transition @ x - x)`` converges to the same ``matrix @ r``,
and the successor-representation TD update ``sr_td_update`` converges to ``matrix``.

Deviations:
    No constants are taken from the papers; ``gamma`` and ``alpha`` are caller
    parameters with no paper-attributed defaults. The uniform policy used to turn a
    multi-action transition table into a single transition matrix is a choice made here,
    not a value from the papers. A destination of ``-1`` in a table means the action is
    not allowed from that node and is excluded from the uniform policy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from neurosush.spatial.graph_world import GraphWorld


def _wide_float(device: torch.device) -> torch.dtype:
    """float64 where the device supports it, float32 on mps."""
    return torch.float32 if device.type == "mps" else torch.float64


def transition_table(world: GraphWorld) -> torch.Tensor:
    """Return the deterministic destination table of a world, shape ``(n_nodes, n_actions)``.

    Entry ``[i, a]`` is the destination node of action ``a`` from node ``i``; a rejected
    boundary action leaves the agent in place, so the entry is ``i``.

    Args:
        world: The graph world to read.

    Returns:
        A long tensor of shape ``(world.size, len(world.deltas))``.
    """
    n = world.size
    actions = len(world.deltas)
    table = torch.zeros(n, actions, dtype=torch.long)
    for i in range(n):
        for a in range(actions):
            table[i, a] = world.step(i, a)
    return table


def transition_matrix(table: torch.Tensor) -> torch.Tensor:
    """Turn a destination table into a uniform-policy transition matrix.

    A destination of ``-1`` marks an action that is not allowed from that node; it is
    excluded from the uniform policy. ``transition[i, j]`` is the fraction of the allowed
    actions from node ``i`` that take it to node ``j``.

    Args:
        table: Destination table of shape ``(n_nodes, n_actions)`` with entries in
            ``{-1} union [0, n_nodes)``.

    Returns:
        A float64 (float32 on mps) tensor of shape ``(n_nodes, n_nodes)`` on ``table``'s
        device whose rows
        sum to one.

    Raises:
        ValueError: If ``table`` is not 2-D, has an out-of-range destination, or a node
            has no allowed action.
    """
    if table.ndim != 2:
        raise ValueError(f"table must be 2-D (n_nodes, n_actions), got shape {tuple(table.shape)}")
    n, actions = table.shape
    if actions < 1:
        raise ValueError(f"table must have at least one action, got {actions}")
    if (table < -1).any() or (table >= n).any():
        bad = int(table[(table < -1) | (table >= n)].flatten()[0])
        raise ValueError(f"table destinations must be in [-1, {n}), got {bad}")
    allowed = table != -1
    allowed_count = allowed.sum(1)
    if (allowed_count == 0).any():
        node = int((allowed_count == 0).nonzero().flatten()[0])
        raise ValueError(f"node {node} has no allowed action")
    dtype = _wide_float(table.device)
    transition = torch.zeros(n, n, dtype=dtype, device=table.device)
    rows = torch.arange(n, device=table.device)
    for a in range(actions):
        mask = allowed[:, a]
        if not bool(mask.any()):
            continue
        transition.index_put_(
            (rows[mask], table[mask, a]),
            1.0 / allowed_count[mask].to(dtype),
            accumulate=True,
        )
    return transition


def transition_matrix_from_walks(walks: Sequence[torch.Tensor]) -> torch.Tensor:
    """Estimate a transition matrix from observed node sequences.

    Each entry of ``walks`` is a 1-D long tensor of visited nodes; consecutive pairs
    count as transitions. ``transition[i, j]`` is the fraction of observed departures from
    ``i`` that landed on ``j``; a node never departed from has a zero row.

    Args:
        walks: A non-empty sequence of 1-D node sequences.

    Returns:
        A float64 (float32 on mps) tensor of shape ``(n_nodes, n_nodes)`` on the input device where
        ``n_nodes`` is one past the largest node index seen.

    Raises:
        ValueError: If ``walks`` is empty, an entry is not 1-D, or a node is negative.
    """
    if len(walks) < 1:
        raise ValueError(f"walks must be non-empty, got {len(walks)}")
    device = walks[0].device
    n = 0
    for walk in walks:
        if walk.ndim != 1:
            raise ValueError(f"each walk must be 1-D, got shape {tuple(walk.shape)}")
        if walk.numel() > 0 and int(walk.min()) < 0:
            raise ValueError(f"node indices must be nonnegative, got {int(walk.min())}")
        n = max(n, int(walk.max()) + 1 if walk.numel() > 0 else 0)
    dtype = _wide_float(device)
    counts = torch.zeros(n, n, dtype=dtype, device=device)
    for walk in walks:
        if walk.numel() < 2:
            continue
        src, dst = walk[:-1].long(), walk[1:].long()
        counts.index_put_((src, dst), torch.ones_like(src, dtype=dtype), accumulate=True)
    rowsum = counts.sum(1, keepdim=True)
    return torch.where(rowsum > 0, counts / rowsum.clamp_min(1), torch.zeros_like(counts))


def successor_matrix(transition: torch.Tensor, gamma: float) -> torch.Tensor:
    """Return the successor matrix ``matrix = (I - gamma * transition)^-1``.

    Args:
        transition: Transition matrix of shape ``(n, n)``.
        gamma: Discount in ``[0, 1)``.

    Returns:
        A tensor of shape ``(n, n)`` in ``transition``'s dtype and device.

    Raises:
        ValueError: If ``transition`` is not square or ``gamma`` is not in ``[0, 1)``.
    """
    if transition.ndim != 2 or transition.shape[0] != transition.shape[1]:
        raise ValueError(f"transition must be square, got shape {tuple(transition.shape)}")
    if not 0.0 <= gamma < 1.0:
        raise ValueError(f"gamma must be in [0, 1), got {gamma}")
    n = transition.shape[0]
    identity = torch.eye(n, dtype=transition.dtype, device=transition.device)
    result: torch.Tensor = torch.linalg.inv(identity - gamma * transition)
    return result


def successor_value(matrix: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Return the value ``matrix @ r`` of a reward vector under the successor matrix.

    Args:
        matrix: Successor matrix of shape ``(n, n)``.
        r: Reward vector of shape ``(n,)``.

    Returns:
        A tensor of shape ``(n,)`` in ``matrix``'s dtype and device.

    Raises:
        ValueError: If ``matrix`` is not square or ``r`` does not match its size.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"matrix must be square, got shape {tuple(matrix.shape)}")
    if r.shape != (matrix.shape[0],):
        raise ValueError(f"r must have shape ({matrix.shape[0]},), got {tuple(r.shape)}")
    return matrix @ r


@dataclass(frozen=True)
class SuccessorEigenvectors:
    """Eigenvectors of a successor matrix, sorted by eigenvalue magnitude.

    ``eigenvectors`` is ``(n, n)`` complex with the eigenvectors as columns, ordered by
    descending ``abs(eigenvalues)``. Each column is phase-normalized so that its
    largest-magnitude entry is real and nonnegative, which makes the result
    deterministic up to the (unavoidable) ordering of equal-magnitude eigenvalues.
    """

    eigenvalues: torch.Tensor
    eigenvectors: torch.Tensor


def successor_eigenvectors(matrix: torch.Tensor) -> SuccessorEigenvectors:
    """Return the eigenvectors of ``matrix``, sorted by eigenvalue magnitude, phase-fixed.

    Args:
        matrix: Successor matrix of shape ``(n, n)``.

    Returns:
        A :class:`SuccessorEigenvectors` with complex ``eigenvalues`` of shape ``(n,)``
        and complex ``eigenvectors`` of shape ``(n, n)`` (columns).

    Raises:
        ValueError: If ``matrix`` is not square.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"matrix must be square, got shape {tuple(matrix.shape)}")
    # mps does not implement eig, so decompose on the CPU there
    source = matrix.cpu() if matrix.device.type == "mps" else matrix
    eigenvalues, eigenvectors = torch.linalg.eig(source)
    order = torch.argsort(eigenvalues.abs(), descending=True, stable=True)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    # Phase-fix each column: make its largest-magnitude entry real and nonnegative.
    pivot = eigenvectors.abs().argmax(0)
    phase = eigenvectors[pivot, torch.arange(eigenvectors.shape[1])]
    phase = torch.where(phase.abs() > 0, phase.abs() / phase, torch.ones_like(phase))
    eigenvectors = eigenvectors * phase[None, :]
    return SuccessorEigenvectors(eigenvalues.to(matrix.device), eigenvectors.to(matrix.device))


def value_iteration(
    x: torch.Tensor, r: torch.Tensor, transition: torch.Tensor, gamma: float, alpha: float
) -> torch.Tensor:
    """Return one step of expected value iteration: ``x + alpha (r + gamma * transition @ x - x)``.

    This is the soft Bellman update for the value function; its fixed point is
    ``successor_value(successor_matrix(transition, gamma), r)``.

    Args:
        x: Current value estimate, shape ``(n,)``.
        r: Reward vector, shape ``(n,)``.
        transition: Transition matrix, shape ``(n, n)``.
        gamma: Discount in ``[0, 1)``.
        alpha: Step size in ``(0, 1]``.

    Returns:
        A tensor of shape ``(n,)`` in the inputs' dtype and device.

    Raises:
        ValueError: If shapes disagree, ``gamma`` is not in ``[0, 1)``, or ``alpha`` is
            not in ``(0, 1]``.
    """
    if transition.ndim != 2 or transition.shape[0] != transition.shape[1]:
        raise ValueError(f"transition must be square, got shape {tuple(transition.shape)}")
    n = transition.shape[0]
    if x.shape != (n,) or r.shape != (n,):
        raise ValueError(f"x and r must have shape ({n},), got {tuple(x.shape)}, {tuple(r.shape)}")
    if not 0.0 <= gamma < 1.0:
        raise ValueError(f"gamma must be in [0, 1), got {gamma}")
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    target = r + gamma * (transition @ x)
    return x + alpha * (target - x)


def sr_td_update(
    matrix: torch.Tensor, state: int, next_state: int, gamma: float, alpha: float
) -> torch.Tensor:
    """Return a new successor matrix with one TD update applied to row ``state``.

    The update is ``M[state] += alpha (onehot(state) + gamma * M[next_state] - M[state])``,
    the successor-representation TD rule (Dayan 1993). Repeated updates along observed
    transitions converge to ``successor_matrix`` of the underlying transition matrix.

    Args:
        matrix: Current successor matrix, shape ``(n, n)``.
        state: The current state index, in ``[0, n)``.
        next_state: The next state index, in ``[0, n)``.
        gamma: Discount in ``[0, 1)``.
        alpha: Step size in ``(0, 1]``.

    Returns:
        A new tensor of shape ``(n, n)`` (the input is not mutated).

    Raises:
        ValueError: If ``matrix`` is not square, an index is out of range, ``gamma`` is
            not in ``[0, 1)``, or ``alpha`` is not in ``(0, 1]``.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"matrix must be square, got shape {tuple(matrix.shape)}")
    n = matrix.shape[0]
    if not 0 <= state < n or not 0 <= next_state < n:
        raise ValueError(f"state and next_state must be in [0, {n}), got {state}, {next_state}")
    if not 0.0 <= gamma < 1.0:
        raise ValueError(f"gamma must be in [0, 1), got {gamma}")
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    onehot = torch.zeros(n, dtype=matrix.dtype, device=matrix.device)
    onehot[state] = 1.0
    result = matrix.clone()
    result[state] = result[state] + alpha * (onehot + gamma * result[next_state] - result[state])
    return result


def truncated_series(transition: torch.Tensor, gamma: float, terms: int) -> torch.Tensor:
    """Return the truncated power series ``sum_{k=0}^{terms-1} (gamma * transition)^k``.

    This converges to :func:`successor_matrix` as ``terms`` grows when the spectral radius
    of ``gamma * transition`` is below one.

    Args:
        transition: Transition matrix of shape ``(n, n)``.
        gamma: Discount in ``[0, 1)``.
        terms: Number of terms to sum (at least one).

    Returns:
        A tensor of shape ``(n, n)`` in ``transition``'s dtype and device.

    Raises:
        ValueError: If ``transition`` is not square, ``gamma`` is not in ``[0, 1)``, or
            ``terms`` is below one.
    """
    if transition.ndim != 2 or transition.shape[0] != transition.shape[1]:
        raise ValueError(f"transition must be square, got shape {tuple(transition.shape)}")
    if not 0.0 <= gamma < 1.0:
        raise ValueError(f"gamma must be in [0, 1), got {gamma}")
    if terms < 1:
        raise ValueError(f"terms must be at least 1, got {terms}")
    n = transition.shape[0]
    total = torch.eye(n, dtype=transition.dtype, device=transition.device)
    power = torch.eye(n, dtype=transition.dtype, device=transition.device)
    for _ in range(terms - 1):
        power = power @ (gamma * transition)
        total = total + power
    return total
