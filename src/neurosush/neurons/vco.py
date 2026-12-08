"""Velocity-controlled oscillator (VCO) model of grid cells (Burgess, Barry, O'Keefe 2007).

A grid cell has a free-running somatic (theta) oscillator and, for each preferred
direction, a dendritic oscillator whose frequency is shifted by the velocity along that
direction. The phase of each oscillator is the time integral of its frequency. For a
preferred direction ``p``:

    f_dend(p) = f_s + k * velocity * cos(heading - p)
    phase(t)  = 2 * pi * integral_0^t f(s) ds

The interference term for direction ``p`` is ``cos(phi_s) + cos(phi_d(p))`` and the cell
rate is the product of these terms over all preferred directions, thresholded at zero:

    rate = max(0, prod_p (cos(phi_s) + cos(phi_d(p))))

Units: frequencies are in Hz and time in seconds, so ``velocity`` is in units per second
and ``k`` has units of seconds per unit (``k * velocity`` is a frequency in Hz). The
pure functions work in these units; the :class:`VelocityControlledOscillator` behavior
converts the network's millisecond ``dt`` to seconds before stepping.

Deviations:
    No constants are taken from the paper; ``f_s``, ``k`` and the preferred directions are
    caller parameters with neutral defaults, not paper-attributed values. The rate is the
    product of the per-direction interference terms thresholded at zero. The hexagonal
    arrangement of three preferred directions 60 degrees apart is imposed by construction
    (the directions are chosen), not an emergent result.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import ClassVar

import torch

from neurosush.core.behavior import Behavior
from neurosush.core.network import NeuronGroup
from neurosush.core.order import Order


def dendritic_frequency(
    f_s: float,
    k: float,
    velocity: torch.Tensor,
    heading: torch.Tensor,
    preferred: float | torch.Tensor,
) -> torch.Tensor:
    """Return the dendritic frequency: ``f_s + k * velocity * cos(heading - preferred)``.

    Args:
        f_s: Somatic frequency in Hz (finite); the dendritic base frequency.
        k: Velocity gain in Hz per unit velocity (finite).
        velocity: Speed, shape ``(T,)`` or scalar, nonnegative.
        heading: Direction of motion in radians, same shape as ``velocity``.
        preferred: Preferred direction in radians, scalar or same shape as ``velocity``.

    Returns:
        A tensor of the dendritic frequency in Hz, in the inputs' dtype and device.

    Raises:
        ValueError: If ``f_s`` or ``k`` is not finite, ``velocity`` is negative, or
            ``heading`` and ``velocity`` shapes disagree.
    """
    if not math.isfinite(f_s):
        raise ValueError(f"f_s must be finite, got {f_s}")
    if not math.isfinite(k):
        raise ValueError(f"k must be finite, got {k}")
    if velocity.shape != heading.shape:
        raise ValueError(
            f"velocity and heading must have the same shape, got {tuple(velocity.shape)} "
            f"and {tuple(heading.shape)}"
        )
    if (velocity < 0).any():
        raise ValueError(f"velocity must be nonnegative, got {float(velocity[velocity < 0][0])}")
    preferred = torch.as_tensor(preferred, dtype=velocity.dtype, device=velocity.device)
    return f_s + k * velocity * torch.cos(heading - preferred)


def phase_step(phase: torch.Tensor, frequency: torch.Tensor, dt: float) -> torch.Tensor:
    """Advance a phase by one Euler step: ``phase + 2 * pi * frequency * dt``.

    Args:
        phase: Current phase in radians, any shape.
        frequency: Frequency in Hz, broadcastable to ``phase``.
        dt: Time step in seconds (positive).

    Returns:
        A tensor of the new phase in radians, in the inputs' dtype and device.

    Raises:
        ValueError: If ``dt`` is not positive.
    """
    if not dt > 0:
        raise ValueError(f"dt must be positive, got {dt}")
    return phase + 2.0 * math.pi * frequency * dt


def interference_rate(somatic_phase: torch.Tensor, dendritic_phase: torch.Tensor) -> torch.Tensor:
    """Return the firing rate: ``max(0, prod_p (cos(somatic) + cos(dendritic_p)))``.

    Args:
        somatic_phase: Somatic oscillator phase in radians, shape ``(...)``.
        dendritic_phase: Dendritic phase in radians, shape ``(..., n_dirs)``; one entry
            per preferred direction.

    Returns:
        A tensor of the rate in ``[0, 2**n_dirs]``, shape ``(...)`` (the direction dim is
        reduced), in the inputs' dtype and device.

    Raises:
        ValueError: If ``dendritic_phase`` has no direction dimension or its leading
            dimensions do not match ``somatic_phase``.
    """
    if dendritic_phase.ndim < 1 or dendritic_phase.shape[:-1] != somatic_phase.shape:
        raise ValueError(
            f"dendritic_phase must have shape somatic_phase + (n_dirs,), got "
            f"{tuple(somatic_phase.shape)} and {tuple(dendritic_phase.shape)}"
        )
    somatic = torch.cos(somatic_phase)
    term = somatic.unsqueeze(-1) + torch.cos(dendritic_phase)
    return torch.clamp_min(term.prod(-1), 0.0)


def envelope_period(
    f_s: float,
    k: float,
    velocity: float,
    heading: float,
    preferred: float,
) -> float:
    """Return the interference envelope period for constant velocity, in seconds.

    The per-direction interference term is ``cos(phi_s) + cos(phi_d)``. Using
    ``cos a + cos b = 2 cos((a+b)/2) cos((a-b)/2)``, this is
    ``2 cos((phi_s + phi_d)/2) cos((phi_s - phi_d)/2)``. With constant velocity the
    dendritic frequency is constant, ``f_d = f_s + k * velocity * cos(heading - preferred)``,
    so the slow (envelope) factor ``cos((phi_s - phi_d)/2)`` has angular frequency
    ``|phi_s - phi_d| / 2 = pi * |f_s - f_d|`` and period ``1 / |f_s - f_d|``. This
    function returns that envelope period.

    Args:
        f_s: Somatic frequency in Hz.
        k: Velocity gain in Hz per unit velocity.
        velocity: Constant speed (nonnegative).
        heading: Direction of motion in radians.
        preferred: Preferred direction in radians.

    Returns:
        The envelope period ``1 / |f_s - f_d|`` in seconds.

    Raises:
        ValueError: If ``f_s == f_d`` (no envelope) or ``velocity`` is negative.
    """
    if velocity < 0:
        raise ValueError(f"velocity must be nonnegative, got {velocity}")
    f_d = f_s + k * velocity * math.cos(heading - preferred)
    if f_s == f_d:
        raise ValueError(f"f_s must differ from f_d, both {f_s}")
    return 1.0 / abs(f_s - f_d)


class VelocityControlledOscillator(Behavior):
    """A VCO grid cell on a neuron group: integrate phases and threshold the interference.

    The group must expose ``velocity`` and ``heading`` (float tensors of shape
    ``group.state_shape``) each step, set by the caller before :meth:`forward`. The
    behavior keeps the somatic phase (shape ``group.state_shape``), the dendritic phase
    (shape ``group.state_shape + (n_dirs,)``) and the thresholded rate (shape
    ``group.state_shape``) on the group as ``vco_somatic_phase``, ``vco_dendritic_phase``
    and ``vco_rate``.

    It runs at ``Order.NOISE`` (280), after the neuron dynamics and before firing.

    The pure functions work in Hz and seconds; the network's ``dt`` is in ms, so the
    behavior advances the phases by ``dt / 1000.0`` seconds each step. The stored phases
    are wrapped modulo ``2 * pi`` every step (the interference term is ``2 * pi`` periodic
    in each phase), so they stay bounded in float32 over long runs.

    Args:
        f_s: Somatic (theta) frequency in Hz (positive).
        k: Velocity gain in Hz per unit of velocity; ``velocity`` is in units per second,
            so ``k`` has units of seconds per unit (``k * velocity`` is a frequency in Hz).
        preferred: Preferred directions in radians, a sequence of at least one finite
            value; one dendritic oscillator is kept per direction.
    """

    order = Order.NOISE
    reads: ClassVar[tuple[str, ...]] = ("velocity", "heading")
    writes: ClassVar[tuple[str, ...]] = ("vco_rate",)

    def __init__(self, *, f_s: float, k: float, preferred: Sequence[float]) -> None:
        if not f_s > 0:
            raise ValueError(f"f_s must be positive, got {f_s}")
        if not math.isfinite(k):
            raise ValueError(f"k must be finite, got {k}")
        if len(preferred) < 1:
            raise ValueError(f"preferred must have at least one direction, got {len(preferred)}")
        for angle in preferred:
            if not math.isfinite(angle):
                raise ValueError(f"preferred must be finite, got {angle}")
        self.f_s = f_s
        self.k = k
        self.preferred = tuple(float(angle) for angle in preferred)
        self._preferred: torch.Tensor

    def initialize(self, group: NeuronGroup) -> None:
        """Allocate the phases and rate on the group and build the preferred tensor once."""
        group.vco_somatic_phase = group.state(0.0)  # type: ignore[attr-defined]
        group.vco_dendritic_phase = (  # type: ignore[attr-defined]
            group.state(0.0).unsqueeze(-1).expand(*group.state_shape, len(self.preferred)).clone()
        )
        group.vco_rate = group.state(0.0)  # type: ignore[attr-defined]
        # build the preferred-direction tensor once; it is constant across steps
        self._preferred = torch.tensor(
            self.preferred, dtype=group.net.dtype, device=group.net.device
        )

    def reset_state(self, group: NeuronGroup) -> None:
        """Zero the phases and the rate."""
        group.vco_somatic_phase.zero_()  # type: ignore[attr-defined]
        group.vco_dendritic_phase.zero_()  # type: ignore[attr-defined]
        group.vco_rate.zero_()  # type: ignore[attr-defined]

    def forward(self, group: NeuronGroup) -> None:
        """Advance both phases by one step and write the thresholded interference rate."""
        if not hasattr(group, "velocity") or not hasattr(group, "heading"):
            raise RuntimeError(
                f"VelocityControlledOscillator on {group.name} needs group.velocity and "
                "group.heading set before forward"
            )
        # the network's dt is in ms; the pure functions use seconds
        dt = group.net.dt / 1000.0
        two_pi = 2.0 * math.pi
        velocity = group.velocity
        heading = group.heading
        f_som = torch.full_like(velocity, self.f_s)
        somatic = group.vco_somatic_phase  # type: ignore[attr-defined]
        dendritic = group.vco_dendritic_phase  # type: ignore[attr-defined]
        somatic = torch.remainder(phase_step(somatic, f_som, dt), two_pi)
        group.vco_somatic_phase = somatic  # type: ignore[attr-defined]
        # add a trailing direction axis so f_dend has shape state_shape + (n_dirs,)
        vel = velocity.unsqueeze(-1)
        head = heading.unsqueeze(-1)
        preferred = self._preferred.reshape((1,) * velocity.ndim + (len(self.preferred),))
        f_dend = dendritic_frequency(self.f_s, self.k, vel, head, preferred)
        dendritic = torch.remainder(phase_step(dendritic, f_dend, dt), two_pi)
        group.vco_dendritic_phase = dendritic  # type: ignore[attr-defined]
        group.vco_rate = interference_rate(somatic, dendritic)  # type: ignore[attr-defined]
