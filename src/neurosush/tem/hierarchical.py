"""Hierarchical multi-stream TEM: one shared hippocampal memory over all streams.

Equations follow Whittington et al. (2020), PDF pp. 21-26: per-stream temporal
filtering of the compressed sensory code (p.22), a block upper triangular
generative memory with per-stream early-stopping attractor (p.24), and
Hebbian memory storage (p.23). The existing single-memory TEM in
``tem/model.py`` is untouched; this module adds the hierarchy next to it.

Deviations:
    The inference memory is all-to-all with full iterations for every stream
    (as in the authors' released code); the paper only specifies the
    generative asymmetry (p.24). The transition MLP hidden size and
    ``paper()``'s hidden=200 follow the authors' released code,
    since the paper's Table S2 is not available. The attractor runs n_streams
    iterations, which equals the paper's 5 only for 5 streams (p.24). Per-stream
    alpha is initialized like ``tem/model.py`` (linspace 2.0 to -2.0), so stream
    0 starts as the fastest filter; the paper does not state an initialization.
    Both attractors clamp to [-1, 1]. ``reliable_fusion`` weights the memory
    correction by retrieval quality, our stabilizing choice, not the paper's.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import comb, isfinite
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neurosush.htm.sdr import random_sdr
from neurosush.memory import hebbian_update
from neurosush.schedule import linear_ramp, step_decay
from neurosush.spatial import GraphWorld, Walk
from neurosush.spatial.batch import BatchedWalk, batched_random_walks, make_worlds
from neurosush.spatial.controls import seen_targets

from .hierarchy import (
    bind_subsampled,
    block_diagonal_mask,
    block_mask,
    hierarchical_attractor,
    stream_slices,
)
from .loss import total_loss
from .model import MLP, Dense, _precision_mean


@dataclass(frozen=True)
class HierarchicalTEMConfig:
    """Hierarchical TEM dimensions and schedules; ramp lengths count updates.

    ``modules[f]`` is the number of g units in stream f and ``project[f]`` the
    number of its first g units bound to the sensory code (2020 PDF p.26).
    Defaults are small for laptop tests; ``paper()`` gives the p.26 sizes.
    """

    sensory: int = 6
    compressed: int = 4
    modules: tuple[int, ...] = (4, 3, 3)
    project: tuple[int, ...] = (2, 2, 2)
    hidden: int = 8
    n_actions: int = 5
    batch: int = 4
    bptt: int = 10
    walk_len: int = 40
    widths: tuple[int, ...] = (2,)
    lr_max: float = 0.01
    lr_min: float = 8e-5
    lr_decay: float = 0.5
    lr_every: int = 4000
    memory_decay: float = 0.9999
    memory_rate: float = 0.5
    decay_ramp: int = 200
    rate_ramp: int = 16000
    latent_ramp: int = 2000
    retention: float = 0.8
    initial_std: float = 0.5
    weight_x_gen: float = 1.0
    weight_x_g: float = 1.0
    weight_x_p: float = 1.0
    weight_p: float = 1.0
    weight_g: float = 1.0
    reg_g: float = 0.01
    reg_p: float = 0.02
    sigma_floor: float = 1e-3
    inference_memory_loss: bool = True
    calibrated_reductions: bool = True
    reliable_fusion: bool = True
    correction_ramp: int = 2000
    reg_p_horizon: int = 4000
    reg_g_horizon: int = 40000000

    def __post_init__(self) -> None:
        for name in (
            "sensory",
            "compressed",
            "hidden",
            "n_actions",
            "batch",
            "bptt",
            "walk_len",
            "lr_every",
            "decay_ramp",
            "rate_ramp",
            "latent_ramp",
            "correction_ramp",
            "reg_p_horizon",
            "reg_g_horizon",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value}")
        for name in ("modules", "project", "widths"):
            values = getattr(self, name)
            if not values or any(
                not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in values
            ):
                raise ValueError(f"{name} must contain positive integers, got {values}")
        if len(self.project) != len(self.modules):
            raise ValueError(
                f"project must have one entry per stream, got {self.project} "
                f"for {len(self.modules)} streams"
            )
        for f, (n, p) in enumerate(zip(self.modules, self.project, strict=True)):
            if p > n:
                raise ValueError(f"project[{f}]={p} exceeds modules[{f}]={n}")
        if any(width < 2 or width > 16 for width in self.widths):
            raise ValueError(f"widths must be in [2, 16], got {self.widths}")
        if self.compressed < 2 or comb(self.compressed, 2) < self.sensory:
            raise ValueError(
                f"compressed={self.compressed} cannot encode "
                f"sensory={self.sensory} uniquely two-hot"
            )
        for name in (
            "lr_max",
            "lr_min",
            "lr_decay",
            "memory_decay",
            "memory_rate",
            "retention",
            "initial_std",
            "weight_x_gen",
            "weight_x_g",
            "weight_x_p",
            "weight_p",
            "weight_g",
            "reg_g",
            "reg_p",
            "sigma_floor",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative, got {value}")
        for name in ("lr_max", "lr_min", "lr_decay", "initial_std", "sigma_floor"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        for name in ("lr_decay", "memory_decay", "retention"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be <= 1, got {getattr(self, name)}")
        if self.lr_min > self.lr_max:
            raise ValueError(f"lr_min={self.lr_min} exceeds lr_max={self.lr_max}")

    @classmethod
    def paper(cls) -> HierarchicalTEMConfig:
        """Sizes from 2020 PDF p.26.

        45 objects, 10 compressed, g [30,30,24,18,18] projecting to the first
        [10,10,8,6,6] units, BPTT 25 (p.26), lambda 0.9999 and eta 0.5 (p.25).
        hidden=200 follows the authors' released code, not the paper.
        """
        return cls(
            sensory=45,
            compressed=10,
            modules=(30, 30, 24, 18, 18),
            project=(10, 10, 8, 6, 6),
            hidden=200,
            bptt=25,
        )

    def schedules(self, iteration: int) -> tuple[float, float, float, float]:
        """Return learning rate, memory decay, memory rate, and latent loss scale."""
        if iteration < 0:
            raise ValueError(f"iteration must be nonnegative, got {iteration}")
        return (
            max(self.lr_min, step_decay(iteration, self.lr_max, self.lr_decay, self.lr_every)),
            linear_ramp(iteration, self.decay_ramp, 0.0, self.memory_decay),
            linear_ramp(iteration, self.rate_ramp, 0.0, self.memory_rate),
            linear_ramp(iteration, self.latent_ramp, 0.0, 1.0),
        )


@dataclass(frozen=True)
class HierarchicalTEMState:
    """Per-walk state; the two memories are tensors rather than parameters.

    Shapes: g (B, sum(G)), x (B, streams, C), gen/inf (B, P, P) with
    P = sum(project[f] * compressed). Units: dimensionless activations.
    """

    g: Tensor
    x: Tensor
    gen: Tensor
    inf: Tensor

    def detach(self) -> HierarchicalTEMState:
        """Cut the graph at a BPTT boundary without changing values."""
        return HierarchicalTEMState(
            self.g.detach(), self.x.detach(), self.gen.detach(), self.inf.detach()
        )


@dataclass(frozen=True)
class HierarchicalTEMOutput:
    """Prediction before observation, reconstructions, and aligned latents.

    Shapes: logits (B, S), g_prior/g_inf (B, sum(G)), p_gen/p_inf (B, P).
    All align with the current observation. Units: logits and activations.
    """

    logits_gen: Tensor
    logits_g: Tensor
    logits_p: Tensor
    g_prior: Tensor
    g_inf: Tensor
    p_gen: Tensor
    p_inf: Tensor
    p_memory: Tensor


class HierarchicalTEM(nn.Module):
    """Multi-stream TEM with one shared hippocampal memory per role.

    The generative memory is block upper triangular (2020 PDF p.24): stream f
    receives input from streams f' >= f only, and its attractor runs
    n_streams - f iterations. The inference memory is all-to-all with full
    iterations. Actions are integer indices in [0, n_actions); the transition
    MLP one-hot encodes them.
    """

    codes: Tensor
    gen_mask: Tensor
    transition_mask: Tensor

    def __init__(self, config: HierarchicalTEMConfig, *, generator: torch.Generator) -> None:
        super().__init__()
        self.config = config
        codes: list[Tensor] = []
        while len(codes) < config.sensory:
            code = random_sdr(config.compressed, 2, generator=generator, device=generator.device)
            if not any(torch.equal(code, old) for old in codes):
                codes.append(code)
        self.register_buffer("codes", torch.stack(codes).float())
        self.g_init = nn.Parameter(
            torch.randn(sum(config.modules), generator=generator, device=generator.device)
            * config.initial_std
        )
        self.transition = MLP(
            config.n_actions,
            config.hidden,
            sum(config.modules) * sum(config.modules),
            generator,
            zero=True,
        )
        self.p_sizes = tuple(p * config.compressed for p in config.project)
        # Each stream has its own mean and sigma MLPs (2020 PDF p.23).
        self.memory_means = nn.ModuleList(
            MLP(p, config.hidden, n, generator)
            for n, p in zip(config.modules, config.project, strict=True)
        )
        self.sigmas = nn.ModuleList(
            MLP(2 * n, config.hidden, 2 * n, generator) for n in config.modules
        )
        self.alpha = nn.Parameter(
            torch.linspace(2.0, -2.0, len(config.modules), device=generator.device)
        )
        if config.reliable_fusion:
            self.path_sigmas = nn.ModuleList(
                MLP(n, config.hidden, n, generator) for n in config.modules
            )
            self.memory_sigmas = nn.ModuleList(
                Dense(2, n, generator, zero=True) for n in config.modules
            )
            # Start by trusting the path, then follow retrieval quality.
            for module in self.memory_sigmas:
                network = cast(Dense, module)
                with torch.no_grad():
                    network.bias.fill_(10.0)
                    network.weight[:, 1].fill_(1.0)
        self.decode_scale = nn.Parameter(torch.ones((), device=generator.device))
        self.decode_bias = nn.Parameter(torch.zeros(config.compressed, device=generator.device))
        self.decoder = MLP(config.compressed, 20 * config.compressed, config.sensory, generator)
        self.register_buffer("gen_mask", block_mask(self.p_sizes))
        self.register_buffer("transition_mask", block_diagonal_mask(config.modules))

    def reset(
        self, batch: int, *, generator: torch.Generator | None = None
    ) -> HierarchicalTEMState:
        """Start a walk from the learned anchor with zero filters and memories.

        The optional generator is retained for compatibility; reset draws no noise.
        """
        if batch < 1:
            raise ValueError(f"batch must be positive, got {batch}")
        device = self.alpha.device
        g = self.g_init.clamp(-1, 1).unsqueeze(0).expand(batch, -1)
        x = torch.zeros(batch, len(self.config.modules), self.config.compressed, device=device)
        p = sum(self.p_sizes)
        memory = torch.zeros(batch, p, p, device=device)
        return HierarchicalTEMState(g, x, memory, memory.clone())

    def _validate_ranges(self, observation: Tensor | None, action: Tensor | None) -> None:
        if observation is not None:
            valid = (observation >= 0) & (observation < self.config.sensory)
            if not torch.equal(valid, torch.ones_like(valid)):
                raise ValueError(
                    f"observation must be in [0, {self.config.sensory}), got {observation}"
                )
        if action is not None:
            valid = (action >= 0) & (action < self.config.n_actions)
            if not torch.equal(valid, torch.ones_like(valid)):
                raise ValueError(f"action must be in [0, {self.config.n_actions}), got {action}")

    def _transition(self, g: Tensor, action: Tensor) -> Tensor:
        """Apply the action's bounded residual matrix to the concatenated g."""
        n = sum(self.config.modules)
        features = (
            action.unsqueeze(-1) == torch.arange(self.config.n_actions, device=action.device)
        ).long()
        weights = (
            self.transition.forward(features.to(g.dtype)).reshape(-1, n, n) * self.transition_mask
        )
        delta = (weights @ g.unsqueeze(-1)).squeeze(-1)
        return (g + delta).clamp(-1, 1)

    def _repeat_to_p(self, g: Tensor) -> Tensor:
        """Repeat each stream's first project[f] g units to its p-space width."""
        return torch.cat(
            [
                g[:, start : start + p].repeat_interleave(self.config.compressed, dim=-1)
                for (start, _), p in zip(
                    stream_slices(self.config.modules), self.config.project, strict=True
                )
            ],
            -1,
        )

    def _retrieve_gen(self, cue: Tensor, memory: Tensor) -> Tensor:
        return hierarchical_attractor(cue, memory, self.p_sizes, retention=self.config.retention)

    def _retrieve_inf(self, cue: Tensor, memory: Tensor) -> Tensor:
        h = F.leaky_relu(cue.clamp(-1, 1), 0.01)
        for _ in range(len(self.config.modules)):
            drive = self.config.retention * h + (memory @ h.unsqueeze(-1)).squeeze(-1)
            h = F.leaky_relu(drive.clamp(-1, 1), 0.01)
        return h

    def _decode(self, patterns: Tensor, stream: int = 0) -> Tensor:
        """Decode sensory logits from one stream's place cells, by default stream 0.

        Stream 1 (index 0) predicts the raw sensory input (2020 PDF p.23 point 4),
        so its chunk is pooled (summed over its project[0] groups), scaled,
        shifted and passed through the decompression MLP (p.21).
        """
        start, stop = stream_slices(self.p_sizes)[stream]
        chunk = patterns[..., start:stop]
        pooled = chunk.reshape(chunk.shape[0], -1, self.config.compressed).sum(1)
        return self.decoder.forward(self.decode_scale * pooled + self.decode_bias)

    def forward(
        self,
        observation: Tensor,
        action: Tensor | None,
        state: HierarchicalTEMState,
        *,
        decay: float | None = None,
        rate: float | None = None,
    ) -> tuple[HierarchicalTEMOutput, HierarchicalTEMState]:
        """Predict observation, infer its latents, then write both fast memories.

        ``action`` leads from the previous observation to this observation; pass
        ``None`` for a walk's initial observation (no transition, prior = state.g).
        ``logits_gen`` never uses its target. Memory remains differentiable
        through the chunk.
        """
        c = self.config
        if observation.shape != (state.g.shape[0],):
            raise ValueError(
                f"observation must have shape {(state.g.shape[0],)}, got {observation.shape}"
            )
        self._validate_ranges(observation, None)
        if action is not None:
            if action.shape != observation.shape:
                raise ValueError(f"action shape must match {observation.shape}, got {action.shape}")
            if action.dtype != torch.long:
                raise ValueError(f"action dtype must be torch.int64, got {action.dtype}")
            self._validate_ranges(None, action)
        codes = self.codes[observation]
        # action=None means no transition (the walk's first observation).
        prior = self._transition(state.g, action) if action is not None else state.g
        # Generative prediction is cued by the prior location only, never the target.
        p_prior = self._retrieve_gen(self._repeat_to_p(prior), state.gen)
        alpha = self.alpha.sigmoid().view(1, -1, 1)
        x = (1 - alpha) * state.x + alpha * codes.unsqueeze(1).expand(-1, len(c.modules), -1)
        sensory = F.normalize(F.relu(x - x.mean(-1, keepdim=True)), dim=-1)
        sensory_cue = torch.cat([sensory[:, f].repeat(1, p) for f, p in enumerate(c.project)], -1)
        p_memory = self._retrieve_inf(sensory_cue, state.inf)
        # Each stream's g is inferred from its own prior and pooled memory only.
        g_slices = stream_slices(c.modules)
        p_slices = stream_slices(self.p_sizes)
        g_chunks = []
        for f, (start, stop) in enumerate(g_slices):
            p_start, p_stop = p_slices[f]
            pooled_f = (
                p_memory[:, p_start:p_stop].reshape(p_memory.shape[0], -1, c.compressed).sum(-1)
            )
            raw_mean_f = self.memory_means[f].forward(pooled_f)
            memory_mean_f = raw_mean_f.clamp(-1, 1)
            prior_f = prior[:, start:stop]
            if c.reliable_fusion:
                error = F.cross_entropy(
                    self._decode(p_memory, f), observation, reduction="none"
                )
                quality = torch.stack((raw_mean_f.square().sum(-1), error), -1).detach()
                sigma_prior_f = (
                    F.softplus(self.path_sigmas[f].forward(state.g[:, start:stop]))
                    + c.sigma_floor
                )
                sigma_memory_f = (
                    F.softplus(self.memory_sigmas[f].forward(quality)) + c.sigma_floor
                )
            else:
                sigma_f = (
                    F.softplus(self.sigmas[f].forward(torch.cat((prior_f, memory_mean_f), -1)))
                    + c.sigma_floor
                )
                sigma_prior_f, sigma_memory_f = sigma_f.chunk(2, -1)
            g_f = _precision_mean(prior_f, memory_mean_f, sigma_prior_f, sigma_memory_f)
            if c.reliable_fusion:
                empty = state.inf.detach().abs().sum((-2, -1)) == 0
                g_f = torch.where(empty.unsqueeze(-1), prior_f, g_f)
            g_chunks.append(g_f)
        g = torch.cat(g_chunks, -1)
        p = torch.cat(
            [
                bind_subsampled(g[:, start:stop], sensory[:, f], p)
                for (start, stop), f, p in zip(
                    stream_slices(c.modules), range(len(c.project)), c.project, strict=True
                )
            ],
            -1,
        )
        p_gen = self._retrieve_gen(self._repeat_to_p(g), state.gen)
        gen = (
            hebbian_update(
                state.gen * self.gen_mask,
                p,
                p_gen,
                decay=c.memory_decay if decay is None else decay,
                rate=c.memory_rate if rate is None else rate,
            )
            * self.gen_mask
        )
        inf = hebbian_update(
            state.inf,
            p,
            p_memory,
            decay=c.memory_decay if decay is None else decay,
            rate=c.memory_rate if rate is None else rate,
        )
        output = HierarchicalTEMOutput(
            self._decode(p_prior),
            self._decode(p_gen),
            self._decode(p),
            prior,
            g,
            p_gen,
            p,
            p_memory,
        )
        return output, HierarchicalTEMState(g, x, gen, inf)


def hierarchical_loss(
    output: HierarchicalTEMOutput,
    target: Tensor,
    config: HierarchicalTEMConfig,
    *,
    iteration: int = 0,
    mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """The TEM objective (2020 PDF p.26), shared with the single-memory model.

    Targets are the observation associated with this output, predicted from
    the preceding state and action. Mask unseen targets when fitting weights.
    """
    return total_loss(output, target, config, iteration=iteration, mask=mask)


def _row(walk: BatchedWalk, row: int) -> Walk:
    return Walk(
        walk.nodes[row],
        walk.observations[row],
        walk.actions[row],
        walk.novel_edge_to_seen[row],
        walk.fraction_seen[row],
    )


def _default_walk_source(config: HierarchicalTEMConfig) -> Callable[[int, int, int], BatchedWalk]:
    """Square graph worlds; small widths use GraphWorld's diagnostic flag."""

    def walk_source(batch: int, length: int, seed: int) -> BatchedWalk:
        if min(config.widths) >= 5:
            worlds = make_worlds(batch, widths=config.widths, sensory=config.sensory, seed=seed)
        else:
            worlds = [
                GraphWorld(
                    config.widths[i % len(config.widths)],
                    sensory=config.sensory,
                    seed=seed * 100003 + i,
                    diagnostic_small=True,
                )
                for i in range(batch)
            ]
        return batched_random_walks(worlds, length, stay=False, valid_only=True)

    return walk_source


def train(
    config: HierarchicalTEMConfig,
    *,
    steps: int,
    seed: int,
    device: str = "cpu",
    walk_source: Callable[[int, int, int], BatchedWalk] | None = None,
) -> tuple[HierarchicalTEM, list[dict[str, float]]]:
    """Fit slow weights with Adam and truncated BPTT through fast memory.

    ``steps`` counts transitions per batch row; walks reset every
    ``walk_len`` transitions. ``walk_source(batch, length, seed)`` returns a
    ``BatchedWalk`` for any world; the default samples square graph worlds.
    Only previously seen targets contribute loss. All randomness is explicit
    and local to the supplied seed.
    """
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    if walk_source is None:
        walk_source = _default_walk_source(config)
    generator = torch.Generator(device=device).manual_seed(seed)
    model = HierarchicalTEM(config, generator=generator).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr_max)
    history: list[dict[str, float]] = []
    completed, walk_number = 0, 0
    while completed < steps:
        length = min(config.walk_len, steps - completed)
        walk = walk_source(config.batch, length, seed + walk_number)
        mask = torch.stack([seen_targets(_row(walk, b)) for b in range(config.batch)]).to(device)
        walk = BatchedWalk(
            walk.nodes.to(device),
            walk.observations.to(device),
            walk.actions.to(device),
            walk.executed_actions.to(device),
            walk.novel_edge_to_seen.to(device),
            walk.fraction_seen.to(device),
        )
        state = model.reset(config.batch)
        for begin in range(1, length + 1, config.bptt):
            iteration = len(history)
            lr, decay, rate, _ = config.schedules(iteration)
            for group in optimizer.param_groups:
                group["lr"] = lr
            if begin == 1:
                _, state = model(walk.observations[:, 0], None, state, decay=decay, rate=rate)
            losses: list[Tensor] = []
            terms: dict[str, list[Tensor]] = {}
            for t in range(begin, min(begin + config.bptt, length + 1)):
                output, state = model(
                    walk.observations[:, t],
                    walk.executed_actions[:, t - 1],
                    state,
                    decay=decay,
                    rate=rate,
                )
                loss, values = hierarchical_loss(
                    output,
                    walk.observations[:, t],
                    config,
                    iteration=iteration,
                    mask=mask[:, t - 1],
                )
                losses.append(loss)
                for name, value in values.items():
                    terms.setdefault(name, []).append(value.detach())
            optimizer.zero_grad()
            loss = torch.stack(losses).mean()
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            state = state.detach()
            record = {name: torch.stack(values).mean().item() for name, values in terms.items()}
            record.update(loss=loss.detach().item(), lr=lr, memory_decay=decay, memory_rate=rate)
            history.append(record)
        completed += length
        walk_number += 1
    return model, history


def accuracy(
    model: HierarchicalTEM,
    config: HierarchicalTEMConfig,
    *,
    steps: int,
    seed: int,
    walk_source: Callable[[int, int, int], BatchedWalk] | None = None,
) -> dict[str, float]:
    """Generative prediction accuracy on novel-edge-to-seen events.

    Each environment starts with empty memory. Novel directed edges into seen
    nodes define the prediction score; the frequency control predicts the most
    frequent identity observed so far.
    """
    if steps < 10:
        raise ValueError(f"steps must be >= 10, got {steps}")
    if walk_source is None:
        walk_source = _default_walk_source(config)
    walk = walk_source(config.batch, steps, seed)
    device = model.alpha.device
    walk = BatchedWalk(
        walk.nodes.to(device),
        walk.observations.to(device),
        walk.actions.to(device),
        walk.executed_actions.to(device),
        walk.novel_edge_to_seen.to(device),
        walk.fraction_seen.to(device),
    )
    was_training = model.training
    model.eval()
    predictions: list[Tensor] = []
    try:
        with torch.no_grad():
            state = model.reset(config.batch)
            _, state = model(walk.observations[:, 0], None, state)
            for t in range(1, steps + 1):
                output, state = model(
                    walk.observations[:, t], walk.executed_actions[:, t - 1], state
                )
                predictions.append(output.logits_gen.argmax(-1).cpu())
    finally:
        model.train(was_training)
    prediction = torch.stack(predictions, 1)
    target = walk.observations[:, 1:].cpu()
    event = walk.novel_edge_to_seen.cpu()
    correct = (prediction == target) & event
    # Online unigram control: most frequent identity observed so far.
    frequency = torch.stack(
        [
            torch.stack(
                [
                    torch.bincount(
                        walk.observations[b, :t].cpu(), minlength=config.sensory
                    ).argmax()
                    for t in range(1, steps + 1)
                ]
            )
            for b in range(config.batch)
        ]
    )
    freq_correct = (frequency == target) & event
    return {
        "accuracy": float(correct.sum()) / float(event.sum().clamp_min(1)),
        "frequency": float(freq_correct.sum()) / float(event.sum().clamp_min(1)),
        "events": int(event.sum()),
    }
