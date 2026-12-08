"""Periodic continuous-attractor grid-cell network (Burak and Fiete 2009).

Rate-equation model of a grid-cell network on an ``n x n`` torus, after Burak
and Fiete (2009, PLoS Comput Biol 5(2) e1000291). The parameter set
:data:`PAPER` is the paper's Methods constants; :data:`PAPER_SHIFT1` is the
same set with the weight shift reduced to 1 (see its note).

The pure functions compute the 2x2 direction labels, the center-surround
kernel, the shifted recurrent input (by FFT on a torus), the velocity drive,
and one Euler step. :class:`GridAttractor` is a thin Behavior that runs the
step inside a neurosush Network, reading a velocity input and writing the
group's activity.

Honesty: this module ports the equations; it does not reproduce the paper's
figures. With these constants and the paper's shift of 2, no pattern grew from small
noise in this implementation (tested at n = 64). The paper's initialization
protocol is not implemented, and this is not a claim that the published result
is wrong. ``PAPER_SHIFT1`` is our
deviation. None of this is a claim about real grid cells.

Deviations from the source: only the periodic rate model is implemented. The
aperiodic variant (the tapered feedforward envelope, Eq. 5), the spiking
variant (Eq. 6), and the paper's initialization protocol (aperiodic pattern
formation plus a 250 ms healing flow) are not ported; the caller supplies the
initial activity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import torch

from neurosush.core.behavior import Behavior
from neurosush.core.network import NeuronGroup
from neurosush.core.order import Order


@dataclass(frozen=True)
class CANParams:
    """A named parameter set for the periodic rate-equation CAN.

    Attributes:
        shift: Weight shift ``l`` in neuron-coordinate units (nonnegative int).
        alpha: Velocity coupling; ``alpha * e.v`` is dimensionless, so ``alpha``
            has units of reciprocal velocity when ``v`` is in m/s.
        lambda_net: Lattice wavelength in neuron-coordinate units (positive).
        gamma_ratio: Ratio ``gamma / beta`` of the kernel exponents (>= 1).
        tau_ms: Membrane time constant, in the unit of ``dt`` (positive).
    """

    shift: int
    alpha: float
    lambda_net: float
    gamma_ratio: float
    tau_ms: float

    def __post_init__(self) -> None:
        if isinstance(self.shift, bool) or not isinstance(self.shift, int):
            raise TypeError(f"shift must be an int, got {self.shift!r}")
        if self.shift < 0:
            raise ValueError(f"shift must be nonnegative, got {self.shift}")
        if not _finite(self.alpha) or self.alpha < 0:
            raise ValueError(f"alpha must be finite and >= 0, got {self.alpha}")
        if not _finite(self.lambda_net) or self.lambda_net <= 0:
            raise ValueError(f"lambda_net must be finite and positive, got {self.lambda_net}")
        if not _finite(self.gamma_ratio) or self.gamma_ratio < 1:
            raise ValueError(f"gamma_ratio must be finite and >= 1, got {self.gamma_ratio}")
        if not _finite(self.tau_ms) or self.tau_ms <= 0:
            raise ValueError(f"tau_ms must be finite and positive, got {self.tau_ms}")


def _finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


#: The paper's Methods constants (Burak and Fiete 2009, Methods, Eq. 1-4).
PAPER = CANParams(
    shift=2,
    alpha=0.10315,
    lambda_net=13.0,
    gamma_ratio=1.05,
    tau_ms=10.0,
)

#: The paper's constants with the weight shift reduced to 1.
#:
#: Deviation: the paper's shift is 2, which formed no pattern from small noise in
#: this implementation (tested at n = 64); a pattern forms at shift 1.
#: This preset exists so the network can be driven into a patterned state;
#: it is not a constant the paper recommends.
PAPER_SHIFT1 = replace(PAPER, shift=1)


def _wrap(z: int, n: int) -> int:
    """The torus coordinate of ``z`` in ``[-n/2, n/2)``."""
    half = n // 2
    return ((z + half) % n) - half


def _check_n(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {n!r}")
    if n < 2 or n % 2 != 0:
        raise ValueError(f"n must be an even int >= 2, got {n}")


def _check_shift(shift: int) -> None:
    if isinstance(shift, bool) or not isinstance(shift, int):
        raise TypeError(f"shift must be an int, got {shift!r}")
    if shift < 0:
        raise ValueError(f"shift must be nonnegative, got {shift}")


def _check_sheet(tensor: torch.Tensor, n: int, name: str) -> None:
    if tensor.shape[-2:] != (n, n):
        raise ValueError(f"{name} must have trailing shape ({n}, {n}), got {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")


def _check_activity(state: torch.Tensor, n: int) -> None:
    _check_sheet(state, n, "state")
    if torch.any(state < 0):
        raise ValueError(f"state must be nonnegative, got min {state.min().item()}")


def _check_tau_dt(tau_ms: float, dt: float) -> None:
    if not _finite(tau_ms) or tau_ms <= 0:
        raise ValueError(f"tau_ms must be finite and positive, got {tau_ms}")
    if not _finite(dt) or dt <= 0:
        raise ValueError(f"dt must be finite and positive, got {dt}")
    if dt > tau_ms:
        raise ValueError(f"dt must be <= tau_ms, got dt={dt}, tau_ms={tau_ms}")


def _check_velocity(vx: float | torch.Tensor, vy: float | torch.Tensor) -> None:
    for name, value in (("vx", vx), ("vy", vy)):
        if isinstance(value, torch.Tensor):
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite, got {value}")
        elif not _finite(value):
            raise ValueError(f"{name} must be finite, got {value}")


def direction_labels(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The 2x2 direction-label tiling of the ``n x n`` sheet.

    Each neuron is assigned one of four cardinal preferred directions, tiled in
    2x2 blocks (Burak and Fiete 2009, Methods, Eq. 2). Returns two integer
    tensors of shape ``(n, n)``: the x-component and the y-component of the
    preferred-direction unit vector ``e``. The paper's tiling is E even/even,
    N even/odd, W odd/even, S odd/odd.

    Args:
        n: Sheet side length (even, >= 2).

    Returns:
        ``(ex, ey)`` integer tensors of shape ``(n, n)`` with values in
        ``{-1, 0, 1}``.
    """
    _check_n(n)
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    even_y, odd_y = yy % 2 == 0, yy % 2 == 1
    even_x, odd_x = xx % 2 == 0, xx % 2 == 1
    ex = torch.where(even_y & even_x, 1, torch.where(odd_y & even_x, -1, 0))
    ey = torch.where(even_y & odd_x, 1, torch.where(odd_y & odd_x, -1, 0))
    return ex, ey


def _check_kernel_params(lambda_net: float, gamma_ratio: float) -> None:
    if not _finite(lambda_net) or lambda_net <= 0:
        raise ValueError(f"lambda_net must be finite and positive, got {lambda_net}")
    if not _finite(gamma_ratio) or gamma_ratio < 1:
        raise ValueError(f"gamma_ratio must be finite and >= 1, got {gamma_ratio}")


def center_surround_kernel(n: int, lambda_net: float, gamma_ratio: float) -> torch.Tensor:
    """The center-surround (all-inhibitory) recurrent weight kernel.

    The paper (Burak and Fiete 2009, Methods, Eq. 3) uses
    ``exp(-gamma |x|^2) - exp(-beta |x|^2)`` with ``beta = 3 / lambda_net^2``
    and ``gamma = gamma_ratio * beta``, indexed by the torus displacement
    ``x in [-n/2, n/2)`` (so ``kernel[0, 0]`` is the self-connection, zero when
    ``gamma_ratio == 1``).

    Args:
        n: Sheet side length (even, >= 2).
        lambda_net: Lattice wavelength in neuron-coordinate units (positive).
        gamma_ratio: Ratio ``gamma / beta`` (>= 1).

    Returns:
        A float tensor of shape ``(n, n)``.
    """
    _check_n(n)
    _check_kernel_params(lambda_net, gamma_ratio)
    # Indexed by the torus displacement; exponents carry beta = 3/lambda_net^2.
    w = torch.tensor([_wrap(z, n) for z in range(n)], dtype=torch.float64)
    wy, wx = torch.meshgrid(w, w, indexing="ij")
    r2 = wy * wy + wx * wx
    beta = 3.0 / lambda_net**2
    return torch.exp(-gamma_ratio * beta * r2) - torch.exp(-beta * r2)


def _direction_masks(n: int) -> list[tuple[torch.Tensor, int, int]]:
    """The four ``(mask, ex, ey)`` weight-shift direction tiles.

    These are the directions the recurrent weights are shifted along (the
    presynaptic direction, Burak and Fiete 2009, Methods, Eq. 2). They equal
    the velocity-drive directions of :func:`direction_labels`.
    """
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    even_y, odd_y = yy % 2 == 0, yy % 2 == 1
    even_x, odd_x = xx % 2 == 0, xx % 2 == 1
    return [
        (even_y & even_x, 1, 0),  # E
        (even_y & odd_x, 0, 1),  # N
        (odd_y & even_x, -1, 0),  # W
        (odd_y & odd_x, 0, -1),  # S
    ]


def recurrent_input(
    state: torch.Tensor,
    n: int,
    shift: int,
    kernel: torch.Tensor,
) -> torch.Tensor:
    """The shifted recurrent input, computed by FFT on a torus.

    Each neuron's activity is shifted by ``shift`` units along its own
    preferred direction (the presynaptic direction, Burak and Fiete 2009,
    Methods, Eq. 2) and the four direction-filtered sheets are combined with
    the kernel by a circular convolution (``ifft2(fft2(kernel) * fft2(q))``).

    Args:
        state: Activity, shape ``(..., n, n)`` (a leading batch is allowed).
        n: Sheet side length (even, >= 2).
        shift: Weight shift ``l`` in neuron-coordinate units (nonnegative).
        kernel: The center-surround kernel of shape ``(n, n)``.

    Returns:
        The recurrent input, same shape as ``state``.
    """
    _check_n(n)
    _check_shift(shift)
    _check_sheet(state, n, "state")
    if kernel.shape != (n, n):
        raise ValueError(f"kernel must have shape ({n}, {n}), got {tuple(kernel.shape)}")
    kernel = kernel.to(state.dtype)
    row, col = state.dim() - 2, state.dim() - 1
    q = torch.zeros_like(state)
    for mask, ex, ey in _direction_masks(n):
        q = q + torch.roll(state * mask.to(state.device), (shift * ey, shift * ex), (row, col))
    return torch.fft.ifft2(torch.fft.fft2(kernel) * torch.fft.fft2(q)).real  # type: ignore[no-any-return]


def velocity_drive(
    n: int,
    alpha: float,
    vx: float | torch.Tensor,
    vy: float | torch.Tensor,
) -> torch.Tensor:
    """The direction-dependent feedforward velocity drive ``B``.

    ``B = 1 + alpha * e.v`` on every neuron, where ``e`` is the neuron's
    preferred direction and ``v = (vx, vy)`` is the velocity (Burak and Fiete
    2009, Methods, Eq. 4).

    Args:
        n: Sheet side length (even, >= 2).
        alpha: Velocity coupling (>= 0).
        vx: Velocity x-component (finite).
        vy: Velocity y-component (finite).

    Returns:
        The drive ``B``, shape ``(n, n)``.
    """
    _check_n(n)
    _check_velocity(vx, vy)
    if not _finite(alpha) or alpha < 0:
        raise ValueError(f"alpha must be finite and >= 0, got {alpha}")
    ex, ey = direction_labels(n)
    # float64 so the drive does not depend on the velocity's dtype (an int label
    # times a Python float would otherwise promote to float32).
    velocity = vx if isinstance(vx, torch.Tensor) else vy
    device = velocity.device if isinstance(velocity, torch.Tensor) else ex.device
    dtype = torch.float32 if device.type == "mps" else torch.float64  # mps has no float64
    ex, ey = ex.to(device=device, dtype=dtype), ey.to(device=device, dtype=dtype)
    # A per-batch velocity (B,) is broadcast over the (n, n) sheet.
    vx = vx.reshape(-1, 1, 1) if isinstance(vx, torch.Tensor) and vx.dim() == 1 else vx
    vy = vy.reshape(-1, 1, 1) if isinstance(vy, torch.Tensor) and vy.dim() == 1 else vy
    return 1.0 + alpha * (ex * vx + ey * vy)


def can_step(
    state: torch.Tensor,
    n: int,
    shift: int,
    kernel: torch.Tensor,
    alpha: float,
    vx: float | torch.Tensor,
    vy: float | torch.Tensor,
    tau_ms: float,
    dt: float,
) -> torch.Tensor:
    """One Euler step of the periodic rate-equation CAN.

    The paper (Burak and Fiete 2009, Methods, Eq. 1) is
    ``s' = s (1 - h) + h * f(recurrent + B)``, where ``h = dt / tau_ms`` and
    ``f(x) = max(x, 0)`` is the rectification.

    Args:
        state: Activity, shape ``(..., n, n)``, nonnegative.
        n: Sheet side length (even, >= 2).
        shift: Weight shift ``l`` (nonnegative).
        kernel: The center-surround kernel of shape ``(n, n)``.
        alpha: Velocity coupling (>= 0).
        vx: Velocity x-component (finite).
        vy: Velocity y-component (finite).
        tau_ms: Membrane time constant, in the unit of ``dt`` (positive).
        dt: Integration step, in the unit of ``tau_ms`` (positive, <= tau_ms).

    Returns:
        The new activity, same shape as ``state``.
    """
    _check_n(n)
    _check_shift(shift)
    _check_activity(state, n)
    _check_tau_dt(tau_ms, dt)
    _check_velocity(vx, vy)
    h = dt / tau_ms
    drive = velocity_drive(n, alpha, vx, vy).to(state.dtype).to(state.device)
    recurrent = recurrent_input(state, n, shift, kernel)
    field = recurrent + drive
    return (1.0 - h) * state + h * torch.clamp(field, min=0.0)


def _step_unchecked(
    state: torch.Tensor,
    velocity: torch.Tensor,
    *,
    masks: list[torch.Tensor],
    shifts: list[tuple[int, int]],
    ex: torch.Tensor,
    ey: torch.Tensor,
    kernel_fft: torch.Tensor,
    alpha: float,
    h: float,
) -> torch.Tensor:
    """One Euler step with no input checks and no host synchronisation.

    Called by :meth:`GridAttractor.forward`. The per-sheet tensors (the four
    direction masks, the direction labels and the FFT of the kernel) are
    precomputed in :meth:`GridAttractor.initialize` on the network's device and
    dtype; this function only applies them, so it performs no host-device
    synchronisation (no ``.item()`` / ``bool()``) and no data-dependent Python
    branch. It is the unchecked counterpart of :func:`can_step`.
    """
    row, col = state.dim() - 2, state.dim() - 1
    q = torch.zeros_like(state)
    for mask, (dy, dx) in zip(masks, shifts, strict=True):
        q = q + torch.roll(state * mask, (dy, dx), (row, col))
    recurrent = torch.fft.ifft2(kernel_fft * torch.fft.fft2(q)).real
    vx = velocity[..., 0]
    vy = velocity[..., 1]
    if vx.dim() > 0:
        vx = vx.reshape(*vx.shape, 1, 1)
        vy = vy.reshape(*vy.shape, 1, 1)
    drive = 1.0 + alpha * (ex * vx + ey * vy)
    field = recurrent + drive
    return (1.0 - h) * state + h * torch.clamp(field, min=0.0)


def bump_displacement(a: torch.Tensor, b: torch.Tensor, n: int) -> tuple[int, int]:
    """The torus displacement of the bump in ``b`` relative to ``a``, in neurons.

    The displacement ``(dy, dx)`` is the offset such that ``b`` is ``a`` rolled
    by ``(dy, dx)``: it is the argmax of the circular cross-correlation
    ``ifft2(fft2(a) * conj(fft2(b)))``, negated and wrapped to ``[-n/2, n/2)``.
    It is a measurement helper for path-integration tests (how far a bump
    pattern has moved between two states); it makes no claim about the
    dynamics that produced the states.

    Args:
        a: First activity state, shape ``(n, n)``, finite.
        b: Second activity state, shape ``(n, n)``, finite.
        n: Sheet side length (even, >= 2).

    Returns:
        ``(dy, dx)`` in neuron units, each in ``[-n/2, n/2)``.
    """
    _check_n(n)
    if a.shape != (n, n):
        raise ValueError(f"a must have shape ({n}, {n}), got {tuple(a.shape)}")
    if b.shape != (n, n):
        raise ValueError(f"b must have shape ({n}, {n}), got {tuple(b.shape)}")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("a and b must be finite")
    corr = torch.fft.ifft2(torch.fft.fft2(a) * torch.conj(torch.fft.fft2(b))).real
    # torch.unravel_index needs torch 2.2; the library supports 2.1
    iy, ix = divmod(int(torch.argmax(corr)), corr.shape[1])
    return _wrap(-iy, n), _wrap(-ix, n)


def _sheet_side(size: int) -> int:
    """The even sheet side ``n`` with ``n * n == size``, or raise."""
    n = math.isqrt(size)
    if n * n != size or n < 2 or n % 2 != 0:
        raise ValueError(f"group size must be the square of an even n >= 2, got {size}")
    return n


class GridAttractor(Behavior):
    """A periodic rate-equation grid-cell CAN on a NeuronGroup.

    Runs the Burak and Fiete (2009) periodic rate model as a self-contained
    dynamical system on the group's activity. Each step it reads the velocity
    from ``group.velocity`` (a ``(2,)`` tensor, or ``(batch, 2)`` in a batched
    network) and writes the new activity to ``group.activity`` (shape
    ``group.state_shape``). Set the velocity in place with
    ``group.velocity.copy_(...)`` to drive a trajectory, which also works while
    a CUDA graph replays the step.

    It runs at ``Order.NEURON_DYNAMICS`` (260): it is a rate model that writes
    the group's activity, the same slot the spiking neuron models use, and it
    reads and writes no membrane, spike or current state, so its position in
    the schedule is otherwise unconstrained.

    Honesty: this runs the equations; it does not reproduce the paper's
    figures. The paper's shift of 2 formed no pattern here; see
    :data:`PAPER_SHIFT1`.

    Args:
        params: A :class:`CANParams` preset (``PAPER`` or ``PAPER_SHIFT1``) or
            a custom set.
        initial: Initial activity: a number, or a tensor of shape
            ``(n * n,)`` (or ``(batch, n * n)`` in a batched network).
    """

    order = Order.NEURON_DYNAMICS
    reads: ClassVar[tuple[str, ...]] = ("velocity",)
    writes: ClassVar[tuple[str, ...]] = ("activity",)
    graph_safe = True
    independent_ok = False

    def __init__(self, params: CANParams, *, initial: float | torch.Tensor = 0.0) -> None:
        self.params = params
        self.initial = initial

    def initialize(self, group: NeuronGroup) -> None:
        """Check the group, allocate the activity and velocity, build the kernel.

        The per-sheet tensors the step needs (the four direction masks, the
        direction labels and the FFT of the kernel) are built once here, on the
        network's device and dtype, so :meth:`forward` performs no host-device
        synchronisation and no tensor creation from Python data.
        """
        n = _sheet_side(group.size)
        _check_tau_dt(self.params.tau_ms, group.net.dt)
        self._n = n
        device, dtype = group.net.device, group.net.dtype
        self._kernel = center_surround_kernel(
            n, self.params.lambda_net, self.params.gamma_ratio
        ).to(dtype=dtype, device=device)
        self._kernel_fft = torch.fft.fft2(self._kernel)
        self._masks = [mask.to(device) for mask, _, _ in _direction_masks(n)]
        self._shifts = [
            (self.params.shift * ey, self.params.shift * ex) for _, ex, ey in _direction_masks(n)
        ]
        ex, ey = direction_labels(n)
        self._ex = ex.to(dtype=dtype, device=device)
        self._ey = ey.to(dtype=dtype, device=device)
        self._h = group.net.dt / self.params.tau_ms
        if isinstance(self.initial, torch.Tensor):
            value = self.initial.to(dtype=dtype, device=device)
            if value.shape == group.state_shape:
                self._initial = value.clone()
            elif value.numel() == group.size:
                self._initial = value.reshape(group.size).expand(group.state_shape).clone()
            else:
                raise ValueError(
                    f"initial must have {group.size} elements or shape "
                    f"{tuple(group.state_shape)}, got {tuple(value.shape)}"
                )
        else:
            self._initial = group.state(self.initial)
        group.activity = self._initial.clone()  # type: ignore[attr-defined]
        batch = () if group.net.batch_size is None else (group.net.batch_size,)
        group.velocity = torch.zeros(  # type: ignore[attr-defined]
            (2,) if not batch else (*batch, 2),
            dtype=group.net.dtype,
            device=group.net.device,
        )

    def reset_state(self, group: NeuronGroup) -> None:
        """Restore the activity to its initial value; the velocity is kept."""
        group.activity.copy_(self._initial)  # type: ignore[attr-defined]

    def forward(self, group: NeuronGroup) -> None:
        """Advance the activity one step from the current velocity.

        Calls :func:`_step_unchecked` with the tensors precomputed in
        :meth:`initialize`, so it performs no host-device synchronisation and
        no data-dependent Python branch (see the class's ``graph_safe``).
        """
        n = self._n
        batch = () if group.net.batch_size is None else (group.net.batch_size,)
        state = group.activity.reshape(*batch, n, n)  # type: ignore[attr-defined]
        v = group.velocity  # type: ignore[attr-defined]
        group.activity = _step_unchecked(  # type: ignore[attr-defined]
            state,
            v,
            masks=self._masks,
            shifts=self._shifts,
            ex=self._ex,
            ey=self._ey,
            kernel_fft=self._kernel_fft,
            alpha=self.params.alpha,
            h=self._h,
        ).reshape(group.state_shape)
