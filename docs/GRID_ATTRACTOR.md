# Periodic continuous-attractor grid-cell network

`neurosush.neurons.grid_attractor` ports the periodic rate-equation
continuous-attractor network of Burak and Fiete (2009, PLoS Comput Biol 5(2)
e1000291) to PyTorch. It is a rate model on an `n x n` torus: a center-surround
recurrent kernel, a 2x2 tiling of four cardinal preferred directions, a
direction-dependent velocity drive, and a rectified Euler step.

Two parameter sets are provided as named presets:

- `PAPER` — the paper's Methods constants (Methods, Eq. 1-4).
- `PAPER_SHIFT1` — the same constants with the weight shift reduced to 1. This
  is a deviation, not a constant the paper recommends (see Honesty). The preset exists so the
  network can be driven into a patterned state.

## Honesty

This module ports the equations; it does **not** reproduce the paper's figures
and makes no claim about real grid cells. With these constants and the paper's
shift of 2, no pattern grew from small noise in this implementation (tested at
n = 64). The paper's initialization protocol is not implemented, and this is not
a claim that the published result is wrong. A pattern does form at shift 1.

## Conventions

| Item | Convention |
|---|---|
| Sheet | `n x n` torus, `n` even and >= 2. Row = y, column = x. |
| Coordinates | Torus displacement in `[-n/2, n/2)` (neuron units). |
| Directions | Four cardinal preferred directions tiled in 2x2 blocks. |
| Recurrent input | Circular (torus) convolution by FFT; exact on the torus. |
| Rectification | `f(x) = max(x, 0)` applied to the total field. |
| Time | `tau_ms` and `dt` share one unit (ms by convention); `h = dt / tau_ms`. |
| Velocity | `v = (vx, vy)`; `alpha * e.v` is dimensionless, so `alpha` has units of reciprocal velocity when `v` is in m/s. |

The direction labels use the paper's tiling: E even/even, N even/odd, W
odd/even, S odd/odd. The recurrent input is a circular (torus) convolution
(`ifft2(fft2(kernel) * fft2(q))`), and the center-surround kernel is indexed by
the torus displacement (self-connection `kernel[0, 0] = 0` when
`gamma_ratio == 1`).

## Public API

All names below live in `neurosush.neurons.grid_attractor`. `n` is the sheet
side length (even, >= 2); a leading batch dimension is allowed on the activity
where noted.

| Name | Inputs and result |
|---|---|
| `CANParams` | Frozen record: `shift`, `alpha`, `lambda_net`, `gamma_ratio`, `tau_ms`. |
| `PAPER` | `CANParams` preset: the paper's Methods constants. |
| `PAPER_SHIFT1` | `CANParams` preset: `PAPER` with the weight shift reduced to 1. |
| `direction_labels` | `n` -> `(ex, ey)` integer tensors `(n, n)`, values in `{-1, 0, 1}`. |
| `center_surround_kernel` | `n`, `lambda_net`, `gamma_ratio` -> float kernel `(n, n)`. |
| `recurrent_input` | `state (... , n, n)`, `n`, `shift`, `kernel (n, n)` -> recurrent input, same shape as `state`. |
| `velocity_drive` | `n`, `alpha`, `vx`, `vy` -> drive `B` `(n, n)`. |
| `can_step` | `state (... , n, n)`, `n`, `shift`, `kernel`, `alpha`, `vx`, `vy`, `tau_ms`, `dt` -> new activity, same shape as `state`. |
| `bump_displacement` | `a (n, n)`, `b (n, n)`, `n` -> `(dy, dx)` in neuron units, each in `[-n/2, n/2)`. |
| `GridAttractor` | `Behavior` on a `NeuronGroup`; reads `group.velocity`, writes `group.activity`. |

### `GridAttractor`

A thin `Behavior` that runs the rate model as a self-contained dynamical system
on the group's activity. It runs at `Order.NEURON_DYNAMICS` (260): it is a rate
model that writes the group's activity, the same slot the spiking neuron models
use, and it reads and writes no membrane, spike or current state, so its
position in the schedule is otherwise unconstrained.

- State on the group: `activity` (shape `group.state_shape`) and `velocity`
  (`(2,)`, or `(batch, 2)` in a batched network).
- Set the velocity in place with `group.velocity.copy_(...)` to drive a
  trajectory; this also works while a CUDA graph replays the step.
- `reset_state` restores `activity` to its initial value and keeps `velocity`.
- The group size must be the square of an even `n >= 2`; `dt` must be <=
  `tau_ms`.
- Batched networks are supported (each batch member uses its own velocity);
  independent networks are refused (`independent_ok = False`).
- `graph_safe = True`: the per-sheet tensors (the four direction masks, the
  direction labels and the FFT of the kernel) are built once in `initialize` on
  the network's device and dtype, and `forward` calls an unchecked internal
  step that performs no host-device synchronisation and no data-dependent
  Python branch.

## Example

```python
import torch
from neurosush.core.network import Network, NeuronGroup
from neurosush.neurons import grid_attractor as ga

net = Network(dt=0.5, dtype=torch.float64)
group = NeuronGroup(net, (1, 8, 8), [ga.GridAttractor(ga.PAPER, initial=0.05)])
net.initialize()
group.velocity.copy_(torch.tensor([0.3, -0.2], dtype=torch.float64))
net.run(10)
print(group.activity.shape)  # torch.Size([64])
```

## Validation

The pure functions are checked in `tests/neurons/test_grid_attractor.py`
against hand-computed values, a direct (non-FFT) sum on a tiny lattice, and
numbers computed once from a read-only numpy prototype of the paper's
equations. The prototype numbers were obtained by running that prototype on
the fixed state `state[y, x] = 0.01 * ((y * 8 + x) % 5 + 1)` (n = 8) and
recording the output at a few indices; the test does not import numpy or the
prototype. Translation equivariance is checked for even rolls only (the 2x2
tiling has period 2, so an odd roll changes the labels). Checkpoint resume is
checked to be bit-exact.

The network is also checked to do something: from a seeded small random
activity, `PAPER_SHIFT1` at n = 64 develops a spatial pattern (the sd grows
from about 0.029 to about 0.083 and the contrast reaches 1.0 after 1500 steps
at zero velocity), whereas the paper's shift 2 stays near-uniform. After a
pattern forms, a constant velocity moves it in the matching direction
(measured by `bump_displacement`), and zero velocity does not translate it.
Finally, a test runs `forward` with `Tensor.item` and `Tensor.__bool__`
monkeypatched to raise, to confirm the step performs no host-device
synchronisation.

## References

- Yoram Burak and Ila R. Fiete. *Accurate Path Integration in Continuous
  Attractor Network Models of Grid Cells*. PLoS Computational Biology, 5(2),
  e1000291, 2009. DOI: `10.1371/journal.pcbi.1000291`.
