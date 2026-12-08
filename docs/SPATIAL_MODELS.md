# Spatial coding models beyond TEM

Two spatial-coding models alongside the Tolman-Eichenbaum Machine (TEM) tools. Both are plain tensor math with a thin class/behavior on top, following the library
conventions (pure functions, validated arguments, seeded generators, no NumPy).

## Successor representation — `neurosush.spatial.successor`

The successor representation (Dayan 1993; Stachenfeld, Botvinick and Gershman 2017) maps a
state to the expected discounted occupancy of every other state. For a transition matrix
`transition` and discount `gamma` in `[0, 1)`:

- `successor_matrix(transition, gamma)` — the closed form `matrix = (I - gamma * transition)^-1`.
- `truncated_series(transition, gamma, terms)` — the power series `sum (gamma * transition)^k`,
  which converges to `matrix` as `terms` grows when the spectral radius of `gamma * transition`
  is below one.
- `successor_value(matrix, r)` — the value `matrix @ r`.
- `value_iteration(x, r, transition, gamma, alpha)` — one step of expected value iteration,
  `x + alpha (r + gamma * transition @ x - x)`, whose fixed point is `matrix @ r`.
- `sr_td_update(matrix, state, next_state, gamma, alpha)` — one successor-representation TD
  update, `M[state] += alpha (onehot(state) + gamma * M[next_state] - M[state])`, returning a
  new tensor. Repeated updates along observed transitions converge to `successor_matrix`.
- `successor_eigenvectors(matrix)` — eigenvectors of `matrix`, sorted by eigenvalue magnitude,
  with a deterministic phase fix (largest-magnitude entry made real and nonnegative).
- `transition_table(world)` / `transition_matrix(table)` / `transition_matrix_from_walks(walks)`
  — build a transition matrix from a `GraphWorld`, a destination table, or observed node
  sequences. A destination of `-1` in a table means the action is not allowed from that node
  and is excluded from the uniform policy; a node with no allowed action is an error.

Works with any `(n_nodes, n_actions)` destination table and with
`spatial.graph_world.GraphWorld`.

## Velocity-controlled oscillator — `neurosush.neurons.vco`

The oscillatory-interference / velocity-controlled-oscillator model of grid cells (Burgess,
Barry, O'Keefe 2007). A grid cell has a free-running somatic (theta) oscillator and, for each
preferred direction, a dendritic oscillator whose frequency is shifted by the velocity along
that direction:

- `dendritic_frequency(f_s, k, velocity, heading, preferred)` —
  `f_s + k * velocity * cos(heading - preferred)`.
- `phase_step(phase, frequency, dt)` — one Euler step of `phase + 2 pi f dt`.
- `interference_rate(somatic_phase, dendritic_phase)` —
  `max(0, prod_p (cos(somatic) + cos(dendritic_p)))`; `dendritic_phase` has one entry per
  preferred direction (a trailing dimension).
- `envelope_period(f_s, k, velocity, heading, preferred)` — the interference envelope period
  `1 / |f_s - f_d|` for constant velocity, where `f_d = f_s + k * velocity * cos(heading - preferred)`.
  Derived from `cos a + cos b = 2 cos((a+b)/2) cos((a-b)/2)`: the slow factor
  `cos((phi_s - phi_d)/2)` has angular frequency `pi * |f_s - f_d|`, so the envelope period is
  `1 / |f_s - f_d|`.
- `VelocityControlledOscillator` — a `Behavior` (order `NOISE`) that integrates the somatic
  phase and one dendritic phase per preferred direction on a neuron group and writes the
  thresholded rate to `group.vco_rate`. The group must expose `velocity` and `heading` each
  step. The behavior takes a tuple of preferred directions (at least one).

Units: the pure functions work in Hz and seconds, so `velocity` is in units per second and
`k` has units of seconds per unit (`k * velocity` is a frequency in Hz). The network's `dt`
is in ms, so the behavior advances the phases by `dt / 1000.0` seconds each step. The stored
phases are wrapped modulo `2 * pi` every step (the interference term is `2 * pi` periodic in
each phase), so they stay bounded in float32 over long runs.

## Caveats

- The equations have not been checked against the text of the two source papers.
  **No constants are attributed to the papers** — `gamma`, `alpha`, `f_s`, `k` and
  the preferred directions are caller parameters with neutral defaults.
- The VCO rate is the product of the per-direction interference terms
  `cos(phi_s) + cos(phi_d(p))`, thresholded at zero.
- The hexagonal arrangement of three preferred directions 60 degrees apart is **imposed by
  construction** (the directions are chosen), not an emergent result. No claim is made that
  grid cells emerge or that the model reproduces the paper.
- The hexagonal test builds its rate map as a **snapshot at somatic phase 0** (t = 0). The
  time terms do not cancel in the interference term (`cos s + cos(s+d) = 2 cos(s+d/2) cos(d/2)`),
  so the map is a single time slice, not a time average; that is enough to score the spatial
  pattern.
