"""Stochastic MPC for network models.

The configuration supplies all dimensions, weights and source groups. Each
controller owns the solver caches for its own fitted objective. No network
directory needs to be on the import path to construct or solve an MPC problem.
"""

from collections import OrderedDict

import numpy as np
from scipy.linalg import block_diag
from scipy.sparse import csr_matrix


from moment_coordinates import GlobalMomentFit, ReducedMomentFit


def build_controller(config, fit, joint=True, previous_mode=None):
    """Condense a fitted model or accept a precomputed reduced oracle cost.

    Use joint=False for mean-only prediction. A joint fit includes the raw
    second moments of the coefficients, including their mean products.
    """
    if config.box_inputs:
        if isinstance(fit, ReducedMomentFit):
            cost = _reduced_fitted_cost(config, fit, joint)
        elif isinstance(fit, np.ndarray):
            cost = fit
        else:
            raise TypeError("Expected a ReducedMomentFit or an augmented objective matrix.")
        return Controller(config, cost)

    if not isinstance(fit, GlobalMomentFit):
        raise TypeError("Expected a GlobalMomentFit in full split coordinates.")
    input_means = np.asarray(fit.demand_means)[..., config.source]
    injection = config.entry * input_means[..., None, :]
    q, r = config.q.diagonal(), config.r.diagonal()
    if joint:
        if fit.raw_moment is None:
            raise ValueError("Joint-moment MPC requires the raw second moment.")
        costs = condensed_full_moments(fit, injection, q, r, config.horizon, previous_mode, config.p_f)
    else:
        modes = range(len(fit.transition)) if previous_mode is None else [previous_mode]
        costs = {mode: condensed_mean(fit, injection, q, r, config.horizon, mode, config.p_f)
                 for mode in modes}
    return Controller(config, costs)


def build_xing_controller(config, fit, solver, *, basis=None):
    """Build joint-moment MPC from the output of fit_xing_mals on either network."""
    if config.box_inputs:
        moments = ReducedMomentFit(fit.mean, config.reduced_basis if basis is None else basis, fit.raw_moment)
        if fit.state_noise is None or fit.demand_noise is None:
            return build_controller(config, moments)
        # Independently verify the two noise maps when the explicit operators fit in memory.
        cost = _xing_reduced_cost(config, fit, solver)
        np.testing.assert_allclose(cost, _reduced_fitted_cost(config, moments, True),
                                   rtol=1e-11, atol=1e-9)
        return build_controller(config, cost)

    for fitted, reference in zip(solver.support, config.coefficient_support, strict=True):
        np.testing.assert_array_equal(fitted, reference)
    moments = GlobalMomentFit(fit.state_matrix[None], np.ones((1, 1)), fit.demands[None],
                              (solver.support,), fit.raw_moment[None])
    return build_controller(config, moments, previous_mode=0)


def split_cost(config, cost):
    """Insert u' R u in the reduced coordinates [w_s, 1-w_s]."""
    if not config.r.any():
        return cost
    result = cost.copy()
    for t in range(config.horizon):
        transform = np.zeros((len(config.source), len(cost)))
        for s in range(len(config.sources)):
            j = config.n + t * len(config.sources) + s
            transform[2*s, j] = 1.
            transform[2*s + 1, j] = -1.
            transform[2*s + 1, -1] = 1.
        result += transform.T @ config.r @ transform
    return result


def build_oracle_data(config, stochastic=True):
    """Return the true objective in reduced coordinates or moments for full splits."""
    if config.box_inputs:
        return _reduced_objective(config, stochastic)
    if stochastic:
        return config.oracle_moments
    return GlobalMomentFit(config.a[None], np.ones((1, 1)), config.b[None],
                           (config.coefficient_support,))


def _reduced_objective(config, stochastic):
    """Backward recursion on [initial state, reduced plan, constant 1]."""
    nx, ns = config.n, len(config.sources)
    n = nx + ns * config.horizon + 1
    stage = np.zeros((n, n))
    stage[:nx, :nx] = config.q
    value = np.zeros_like(stage)
    value[:nx, :nx] = config.p_f
    state_noise = np.zeros_like(stage)
    state_noise[:nx, :nx] = config.D
    for h in reversed(range(config.horizon)):
        M = np.eye(n)
        M[:nx, :nx] = config.a
        source = np.zeros((ns, n, n))
        for s in range(ns):
            source[s, :nx, nx + ns*h + s] = config.direction[:, s]
            source[s, :nx, -1] = config.base[:, s]
            M += config.b[s] * source[s]
        updated = stage + M.T @ value @ M
        if stochastic:
            updated += config.var_xi * state_noise.T @ value @ state_noise
            for s in range(ns):
                for r in range(ns):
                    updated += config.cov_b[s, r] * source[s].T @ value @ source[r]
        value = (updated + updated.T) / 2
    return split_cost(config, value)


def _split_coordinates(sources):
    """Map [w, 1] to [sqrt(S/2), (2w - 1) / sqrt(2)] for a pair of links per source."""
    transform = np.zeros((sources + 1, sources + 1))
    transform[0, -1] = np.sqrt(sources / 2.)
    transform[1:, :-1] = np.sqrt(2.) * np.eye(sources)
    transform[1:, -1] = -1. / np.sqrt(2.)
    return transform


def _reduced_fitted_cost(config, fit, joint):
    """Condense the reduced coefficient moments onto [x, w(0), ..., w(H-1), 1]."""
    n, s, horizon = config.n, len(config.sources), config.horizon
    m = s + 1
    width = n + m
    mean = fit.mean
    raw = fit.raw_moment if joint else np.outer(mean, mean)
    if raw is None:
        raise ValueError("Joint-moment MPC requires the raw second moment.")
    matrices = fit.basis @ block_diag(np.eye(n), _split_coordinates(s))
    average = np.einsum("k,kij->ij", mean, matrices)
    flattened = matrices.transpose(1, 2, 0).reshape(n * width, len(mean))
    moment = (flattened @ raw @ flattened.T).reshape(n, width, n, width)
    moment = moment.transpose(0, 2, 1, 3).reshape(n * n, width * width)
    a, b = average[:, :n], average[:, n:]
    powers = [np.linalg.matrix_power(a, h) for h in range(horizon)]
    big = np.zeros((n + m * horizon, n + m * horizon))
    future = config.p_f
    for h in reversed(range(horizon)):
        i = slice(n + m * h, n + m * (h + 1))
        blocks = (future.ravel() @ moment).reshape(width, width)
        cross = blocks[n:, :n]
        big[i, i] = blocks[n:, n:]
        big[i, :n] = cross @ powers[h]
        big[:n, i] = big[i, :n].T
        for j in range(h):
            k = slice(n + m * j, n + m * (j + 1))
            big[i, k] = cross @ powers[h-j-1] @ b
            big[k, i] = big[i, k].T
        future = config.q + blocks[:n, :n]
    big[:n, :n] = future
    # Share one affine coordinate across all prediction steps.
    mapping = np.zeros((big.shape[0], n + s * horizon + 1))
    mapping[:n, :n] = np.eye(n)
    for h in range(horizon):
        row, col = n + m * h, n + s * h
        mapping[row:row+s, col:col+s] = np.eye(s)
        mapping[row+s, -1] = 1.
    cost = mapping.T @ big @ mapping
    cost = split_cost(config, (cost + cost.T) / 2)
    if not joint:
        # A zero estimated demand leaves its split undetermined in the state
        # prediction. Preserve the equal-split tie break of Algorithm 1.
        for source in np.flatnonzero(mean[-s:] == 0):
            if config.r[2*source:2*source+2].any():
                continue
            indices = np.arange(n + source, n + s * horizon, s)
            cost[indices, indices] = 1.
            cost[indices, -1] = cost[-1, indices] = -.5
    return cost


def _xing_reduced_cost(config, fit, solver):
    """Independently propagate the Xing state and input covariance operators."""
    n, s, horizon = config.n, len(config.sources), config.horizon
    a, b = fit.state_matrix, solver.input_matrix(fit.demands)
    state_basis = solver.dense_maps.state_coordinates
    input_basis = solver.dense_maps.input_coordinates
    coefficients = n + s * horizon + 1
    stage = np.zeros((coefficients, coefficients))
    stage[:n, :n] = config.q
    value = np.zeros_like(stage)
    value[:n, :n] = config.p_f
    coordinates = _split_coordinates(s)
    for h in reversed(range(horizon)):
        input_map = np.zeros((s + 1, coefficients))
        input_map[:, -1] = coordinates[:, -1]
        start = n + s * h
        input_map[:, start:start+s] = coordinates[:, :-1]
        nominal = np.eye(coefficients)
        nominal[:n] = b @ input_map
        nominal[:n, :n] += a
        state_weight = state_basis @ value[:n, :n].ravel()
        state_noise = (state_basis.T @ (fit.state_noise.T @ state_weight)).reshape(n, n)
        input_noise = (input_basis.T @ (fit.demand_noise.T @ state_weight)).reshape(s + 1, s + 1)
        value = stage + nominal.T @ value @ nominal + input_map.T @ input_noise @ input_map
        value[:n, :n] += state_noise
    return split_cost(config, (value + value.T) / 2)


def _quadratic_pullback(support, raw_moment, states, inputs):
    """Map vec(P) to vec(E[M.T @ P @ M]) for the physical split matrix M."""
    rows, columns, indices = support
    width = states + inputs
    weights = raw_moment[indices[:, None], indices]
    cost_indices = columns[:, None] * width + columns
    value_indices = rows[:, None] * states + rows
    return csr_matrix((weights.ravel(), (cost_indices.ravel(), value_indices.ravel())),
                      shape=(width**2, states**2))


def condensed_full_moments(fit, injection, state_weights, split_weights, horizon, previous_mode, terminal):
    """Backward recursion with all estimated coefficient cross-moments."""
    n, m = injection.shape[-2:]
    mode_count = len(fit.modes)
    state_diag = np.arange(n)
    input_diag = n + np.arange(m)
    size = n + m
    injections = np.broadcast_to(injection, (mode_count, n, m))
    means = np.concatenate((fit.modes, injections), axis=2)
    raw_moments = np.broadcast_to(fit.raw_moment, (mode_count, *fit.raw_moment.shape[-2:]))
    operators = [_quadratic_pullback(support, raw, n, m)
                 for support, raw in zip(fit.supports, raw_moments)]
    values = np.broadcast_to(terminal, (mode_count, n, n))
    previous_modes = list(range(mode_count)) if previous_mode is None else [previous_mode]
    for step in range(horizon):
        width = n + (step + 1) * m
        conditioned = np.empty((mode_count, width, width))
        for mean, operator, future, objective in zip(means, operators, values, conditioned):
            weighted = operator @ future[:n, :n].ravel()
            objective[:size, :size] = weighted.reshape(size, size)
            objective[:size, size:] = mean.T @ future[:n, n:]
            objective[size:, :size] = objective[:size, size:].T
            objective[size:, size:] = future[n:, n:]
        transition = (fit.transition[previous_modes] if step == horizon - 1 else fit.transition)
        values = (transition @ conditioned.reshape(mode_count, -1)).reshape(-1, width, width)
        values[:, state_diag, state_diag] += state_weights
        values[:, input_diag, input_diag] += split_weights
    return {mode: (value + value.T) * .5 for mode, value in zip(previous_modes, values)}


def condensed_mean(predictor, injection, state_weights, split_weights, horizon, previous_mode, terminal):
    """Forward mean recursion with columns for only the inputs applied so far."""
    modes = predictor.modes
    n, m = injection.shape[-2:]
    mode_count = len(modes)
    objective = np.zeros((n + horizon * m, n + horizon * m))
    objective[:n, :n] = np.diag(state_weights)
    response = np.zeros((mode_count, n, n))
    response[previous_mode] = np.eye(n)
    probability = np.eye(mode_count)[previous_mode]
    for step in range(horizon):
        start = n + step * m
        stop = start + m
        probability = probability @ predictor.transition
        inherited = predictor.transition.T @ response.reshape(mode_count, -1)
        response = np.empty((mode_count, n, stop))
        response[:, :, :start] = modes @ inherited.reshape(mode_count, n, start)
        response[:, :, start:] = probability[:, None, None] * injection
        total = response.sum(axis=0)
        weights = terminal.diagonal() if step == horizon - 1 else state_weights
        objective[:stop, :stop] += total.T @ (weights[:, None] * total)
        diag = np.arange(start, stop)
        objective[diag, diag] += split_weights
    return (objective + objective.T) * .5


class Controller:
    """Solve one active-set MPC problem per fitted objective and mode."""

    def __init__(self, config, cost):
        self.config = config
        self.horizon = config.horizon
        self.matrices = cost if isinstance(cost, dict) else {0: cost}
        self.solvers = {}
        if config.box_inputs:
            self._solver(0)

    @property
    def cost(self):
        """Objective used by a single-mode controller."""
        return self.matrices[0]

    def _solver(self, mode):
        if mode not in self.solvers:
            self.solvers[mode] = ActiveSetPolicy(self.config, self.matrices[mode])
        return self.solvers[mode]

    def plan(self, x, previous_mode=0, initial=None):
        """Return one horizon of split fractions for a single state."""
        if np.ndim(x) != 1:
            raise ValueError("plan expects one state vector. Use plans for a batch.")
        return self.plans(x, previous_mode, initial=initial)[0]

    def plans(self, states, previous_mode=0, initial=None):
        """Return plans of shape (batch, horizon, number of split variables)."""
        states = np.atleast_2d(states)
        width = self.config.plan_width
        if self.config.box_inputs:
            plans, _ = self.solvers[0].solve(states, initial=initial)
        else:
            modes = np.broadcast_to(previous_mode, (len(states),))
            plan_size = self.horizon * width
            plans = np.empty((len(states), plan_size))
            guesses = None if initial is None else np.asarray(initial).reshape(len(states), plan_size)
            for mode in np.unique(modes):
                rows = np.flatnonzero(modes == mode)
                warm = None if guesses is None else guesses[rows]
                plans[rows], _ = self._solver(mode).solve(states[rows], initial=warm)
        return plans.reshape(len(states), self.horizon, width)

    def shift(self, plan):
        """Shift one step and retain the batch axis used by full-split checkpoints."""
        shifted = np.concatenate((plan[1:], plan[-1:]), axis=0)
        return shifted if self.config.box_inputs else shifted[None]


class ActiveSetPolicy:
    """Solve a fixed MPC objective for one or more states in the given split coordinates."""

    def __init__(self, config, cost):
        size = config.n + config.horizon * config.plan_width + int(config.box_inputs)
        cost = np.asarray(cost, dtype=float)
        if cost.shape != (size, size):
            raise ValueError(f"Expected an MPC objective of shape {(size, size)}, got {cost.shape}.")
        if not np.isfinite(cost).all():
            raise ValueError("Nonfinite MPC objective.")
        solver = _BoxActiveSet if config.box_inputs else _SimplexActiveSet
        self._solver = solver(config, cost)
        self.size = config.horizon * config.plan_width
        self.n = config.n

    def solve(self, states, *, initial=None):
        """Return flat plans and the active bounds for the batch."""
        states = np.atleast_2d(states)
        if states.ndim != 2 or states.shape[1] != self.n or not len(states) or not np.isfinite(states).all():
            raise ValueError("Expected a nonempty batch of finite state vectors.")
        if initial is not None:
            initial = np.asarray(initial, dtype=float).reshape(len(states), self.size)
            if not np.isfinite(initial).all():
                raise ValueError("A warm start must be finite.")
        return self._solver.solve(states, initial=initial)


class _BoxActiveSet:
    """Solve box QPs for a single fitted cost, grouping states by active bounds."""

    def __init__(self, config, cost):
        # For z = [x, 1], the gradient up to a factor of two is H w + B z.
        state_count = config.n
        plan = slice(state_count, -1)
        self.hessian = cost[plan, plan]
        self.linear = np.column_stack((cost[plan, :state_count], cost[plan, -1]))
        # Zero fitted demands can leave some fractions entirely free. Resolve
        # just these exact ties at one half without altering any priced coordinate.
        unused = ~np.any(self.hessian, axis=1) & ~np.any(self.linear, axis=1)
        if unused.any():
            self.hessian = self.hessian.copy()
            self.hessian[unused, unused] = 1.
            self.linear[unused, -1] = -.5
        self.scale = 1. / np.sqrt(np.maximum(np.diag(self.hessian), np.finfo(float).eps))
        self.cache = {}

    def face(self, bounds):
        """Map [x, 1] to the minimizer with these lower and upper bounds fixed."""
        key = bounds.tobytes()
        if key not in self.cache:
            free = bounds == 0
            upper = bounds == 1
            coefficients = np.zeros_like(self.linear)
            coefficients[upper, -1] = 1.
            if free.any():
                # H_FF w_F = -B_F z - H_FU 1. Lower bounds contribute zero.
                rhs = -self.linear[free]
                rhs[:, -1] -= self.hessian[np.ix_(free, upper)].sum(axis=1)
                d = self.scale[free, None]
                matrix = d * self.hessian[np.ix_(free, free)] * d.T
                try:
                    solution = np.linalg.solve(matrix, d * rhs)
                except np.linalg.LinAlgError:
                    solution = np.linalg.lstsq(matrix, d * rhs, rcond=None)[0]
                    if not np.allclose(matrix @ solution, d * rhs, atol=1.e-9, rtol=1.e-9):
                        raise ArithmeticError("Inconsistent box face equations.")
                coefficients[free] = d * solution
            self.cache[key] = coefficients.T
        return self.cache[key]

    def solve(self, states, *, initial=None):
        """Return flat plans and working-set signs (-1 lower, 0 free, +1 upper)."""
        z = np.column_stack((states, np.ones(len(states))))
        linear = z @ self.linear.T
        shape = linear.shape
        if initial is None:
            plans = np.full(shape, .5)
        else:
            plans = np.clip(initial.reshape(shape), 0., 1.)
        bounds = (plans == 1.).astype(np.int8) - (plans == 0.).astype(np.int8)
        pending = np.arange(len(states))
        tolerance = 1e-12
        for _ in range(10 * shape[1]):
            # Each iteration either adds a blocking bound, drops a bound with
            # the wrong multiplier sign, or accepts the current face.
            if len(pending) == 1:
                candidates = z[pending] @ self.face(bounds[pending[0]])
            else:
                faces, groups = np.unique(bounds[pending], axis=0, return_inverse=True)
                candidates = np.empty((len(pending), shape[1]))
                for number, face in enumerate(faces):
                    group = np.flatnonzero(groups == number)
                    candidates[group] = z[pending[group]] @ self.face(face)

            below = candidates < -tolerance
            above = candidates > 1. + tolerance
            blocked = (below | above).any(axis=1)
            moving = pending[blocked]
            if len(moving):
                current = plans[moving]
                direction = candidates[blocked] - current
                ratios = np.full_like(direction, np.inf)
                np.divide(-current, direction, out=ratios, where=below[blocked])
                np.divide(1. - current, direction, out=ratios, where=above[blocked])
                hit = ratios.argmin(axis=1)
                row = np.arange(len(moving))
                step = ratios[row, hit]
                plans[moving] = np.clip(current + step[:, None] * direction, 0., 1.)
                upper = above[blocked][row, hit]
                plans[moving, hit] = upper
                bounds[moving, hit] = np.where(upper, 1, -1)

            feasible = pending[~blocked]
            if len(feasible):
                values = np.clip(candidates[~blocked], 0., 1.)
                plans[feasible] = values
                gradient = values @ self.hessian.T + linear[feasible]
                # Scale each residual by its own dot products. Early fitted
                # horizon costs can differ substantially across coordinates.
                scale = (np.abs(values) @ np.abs(self.hessian).T
                         + np.abs(z[feasible]) @ np.abs(self.linear).T)
                scaled = gradient / np.maximum(scale, 1.)
                # A lower bound needs a nonnegative gradient, an upper bound
                # a nonpositive one. Release the worst offending bound.
                violation = bounds[feasible] * scaled
                release = violation.max(axis=1) > tolerance
                dropped = feasible[release]
                if len(dropped):
                    bounds[dropped, violation[release].argmax(axis=1)] = 0
                projected = values - np.clip(values - scaled, 0., 1.)
                if not np.all(np.abs(projected[~release]) <= 1e-9):
                    raise ArithmeticError("Box-QP optimality check failed.")
                pending = np.concatenate((moving, dropped))
            else:
                pending = moving
            if not len(pending):
                return plans, bounds
        raise RuntimeError("The box QP active set did not converge.")


class _SimplexActiveSet:
    """Solve the full split QP with a unit-sum constraint per source and stage."""

    MAX_CACHED_FACES = 512

    def __init__(self, config, cost):
        self.hessian = cost[config.n:, config.n:]
        self.cross = cost[:config.n, config.n:]
        self.horizon = config.horizon
        self.width = config.plan_width
        self.sizes = config.sizes
        group_map = np.eye(len(config.sources))[:, config.source]
        self.groups = np.kron(np.eye(self.horizon), group_map)
        self.demand = np.ones(self.horizon * len(config.sources))
        self.cache = OrderedDict()
        self.start = None
        self.equilibrate = False

    def _project_flows(self, values):
        """Euclidean projection on the source simplices at each plan stage."""
        z = values.reshape(-1, self.horizon, self.width)
        projected = np.empty_like(z)
        start = 0
        for size, demand in zip(self.sizes, self.demand[:len(self.sizes)]):
            group = z[:, :, start:start + size]
            ordered = np.sort(group, axis=-1)[..., ::-1]
            thresholds = (np.cumsum(ordered, axis=-1) - demand) / np.arange(1, size + 1)
            threshold = thresholds.max(axis=-1, keepdims=True)
            projected[:, :, start:start + size] = np.maximum(group - threshold, 0.)
            start += size
        return projected.reshape(values.shape)

    def _initial_plan(self, reference_state):
        """Build a feasible starting point only for a cold solve."""
        unconstrained = np.zeros(len(self.hessian), dtype=bool)
        _, response, _ = self.face(unconstrained)
        guess = np.r_[reference_state, 1.] @ response
        return self._project_flows(guess[None])[0]

    def face(self, active):
        key = active.tobytes()
        if key not in self.cache:
            free = np.flatnonzero(~active)
            equality = self.groups[:, free]
            size = len(self.demand)
            system = np.block([
                [self.hessian[np.ix_(free, free)], equality.T],
                [equality, np.zeros((size, size))],
            ])
            rhs = np.block([
                [-self.cross[:, free].T, np.zeros((len(free), 1))],
                [np.zeros((size, self.cross.shape[0])), self.demand[:, None]],
            ])
            if self.equilibrate:
                # Symmetric diagonal scaling of the KKT system. Normalize the
                # constraint rows after scaling the free primal coordinates.
                h = np.abs(np.diag(system)[:len(free)])
                primal = 1. / np.sqrt(np.where(h > 0., h, 1.))
                dual = 1. / np.linalg.norm(equality * primal, axis=1)
                scale = np.r_[primal, dual]
                system = scale[:, None] * system * scale[None, :]
                rhs = scale[:, None] * rhs
            try:
                coefficients = np.linalg.solve(system, rhs)
            except np.linalg.LinAlgError:
                # A zero fitted source with zero input cost leaves its fractions free.
                # The least-norm KKT solution splits tied outlets equally.
                coefficients = np.linalg.lstsq(system, rhs, rcond=None)[0]
                if not np.allclose(system @ coefficients, rhs, atol=1.e-9, rtol=1.e-9):
                    raise ArithmeticError("Inconsistent simplex face equations.")
            if self.equilibrate:
                coefficients *= scale[:, None]
            if len(self.cache) == self.MAX_CACHED_FACES:
                self.cache.popitem(last=False)
            self.cache[key] = (free, coefficients[:len(free)].T, coefficients[len(free):].T)
        else:
            self.cache.move_to_end(key)
        return self.cache[key]

    def solve(self, states, *, initial=None):
        x = np.column_stack((states, np.ones(len(states))))
        linear = states @ self.cross
        if initial is None:
            if self.start is None:
                self.start = self._initial_plan(states[0])
            flows = np.tile(self.start, (len(states), 1))
            active = flows == 0.
        else:
            flows = initial.copy()
            group_sums = flows @ self.groups.T
            roundoff = ((flows.min(axis=1) < 0.) |
                        (np.max(np.abs(group_sums - self.demand), axis=1) > 1.e-10))
            if roundoff.any():
                flows[roundoff] = self._project_flows(flows[roundoff])
            active = flows == 0.
        pending = np.arange(len(states))
        bound_tolerance = 1.e-10
        feasibility_tolerance = bound_tolerance
        for _ in range(3 * len(self.hessian)):
            faces, groups = np.unique(np.packbits(active[pending], axis=1), axis=0, return_inverse=True)
            waiting = []
            for number in range(len(faces)):
                rows = pending[groups == number]
                face = active[rows[0]].copy()
                free, response, multiplier = self.face(face)
                candidate = x[rows] @ response
                feasible = candidate.min(axis=1) >= -feasibility_tolerance
                moving = rows[~feasible]
                if len(moving):
                    current = flows[np.ix_(moving, free)]
                    destination = candidate[~feasible]
                    direction = destination - current
                    ratios = np.full_like(direction, np.inf)
                    np.divide(-current, direction, out=ratios, where=destination < -feasibility_tolerance)
                    first = ratios.argmin(axis=1)
                    indices = np.arange(len(first))
                    step = ratios[indices, first]
                    next_flow = current + step[:, None] * direction
                    next_flow[indices, first] = 0
                    flows[np.ix_(moving, free)] = next_flow
                    active[moving, free[first]] = True
                    waiting.extend(moving)
                rows = rows[feasible]
                if len(rows):
                    flows[np.ix_(rows, free)] = candidate[feasible]
                    bound = np.flatnonzero(face)
                    if len(bound):
                        reduced = (flows[rows] @ self.hessian[:, bound] + linear[np.ix_(rows, bound)]
                                   + (x[rows] @ multiplier) @ self.groups[:, bound])
                        release = reduced.min(axis=1) < -bound_tolerance
                        selected = rows[release]
                        active[selected, bound[reduced[release].argmin(axis=1)]] = False
                        waiting.extend(selected)
            if not waiting:
                # Correct roundoff at binding constraints before applying a split.
                negative = flows.min(axis=1) < 0.
                if negative.any():
                    flows[negative] = self._project_flows(flows[negative])
                    active[negative] = flows[negative] == 0.
                # Use a common scaling for each row. Coordinate-wise scaling
                # would change the equality multipliers on a simplex.
                product = flows @ self.hessian.T
                gradient = product + linear
                magnitude = np.maximum(1., np.max(np.abs(product) + np.abs(linear), axis=1, keepdims=True))
                residual = flows - self._project_flows(flows - gradient / magnitude)
                if not np.isfinite(residual).all():
                    raise ArithmeticError("Nonfinite simplex optimality residual.")
                failed = ((np.max(np.abs(residual), axis=1) > 1.e-8)
                          | (np.max(np.abs(flows @ self.groups.T - self.demand), axis=1) > 1.e-9))
                if failed.any():
                    # A roundoff correction can change the optimal face when
                    # fitted costs are ill-conditioned. Resolve only the affected
                    # rows with the corrected bounds and recheck both tolerances.
                    if not self.equilibrate:
                        self.equilibrate = True
                        self.cache.clear()
                    pending = np.flatnonzero(failed)
                    active[pending] = flows[pending] <= 0.
                    feasibility_tolerance = 0.
                    continue
                if initial is None:
                    self.start = flows[0].copy()
                return flows, active
            pending = np.asarray(waiting, dtype=int)
        raise RuntimeError("The simplex QP active set did not converge.")
