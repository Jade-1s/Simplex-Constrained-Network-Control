"""Open-loop input design, trajectory generation and Xing MALS for network models.

A solver owns one network's topology, conservation groups and input coordinates.
Dense and sparse refer to numerical storage, independently of the experiment's
choice of input coordinates. No network-specific estimation modules are imported.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.linalg import block_diag, eigh, null_space
from scipy.sparse import csr_matrix

from experiment_settings import DESIGN_SEED
from moment_coordinates import conservation_matrix, conservation_scaling, symmetric_basis
from proposed_moment_identification import ConservingMeanSolver


SCHEDULE_PERIOD = 50
# Limit each large regression buffer separately. Multiple arrays and the LAPACK
# workspace may be live together, so this is not a bound on process memory.
_MAX_DESIGN_ELEMENTS = 32 * 1024**2 // np.dtype(float).itemsize


@dataclass(frozen=True)
class XingInputSchedule:
    """One period of input-law parameters and moments in regression coordinates."""

    alpha: np.ndarray
    mean: np.ndarray
    raw: np.ndarray
    beta: np.ndarray | None = None


@dataclass(frozen=True)
class OpenLoopData:
    """Aligned state paths, applied splits, paired disturbances and scheduled moments."""

    states: np.ndarray
    splits: np.ndarray
    draws: tuple
    input_mean: np.ndarray
    input_raw: np.ndarray


def _source_groups(sizes):
    return np.split(np.arange(sum(sizes)), np.cumsum(sizes)[:-1])


def input_schedule(net):
    """Design independent Beta splits or one Dirichlet vector per source."""
    if net.box_inputs:
        rng = np.random.Generator(np.random.PCG64(DESIGN_SEED))
        split_mean = rng.uniform(0.1, 0.9, size=(SCHEDULE_PERIOD, len(net.sources)))
        concentration = np.exp(rng.uniform(np.log(0.5), np.log(5.0), size=split_mean.shape))
        split_variance = split_mean * (1.0 - split_mean) / (1.0 + concentration)
        # The unit common direction has coefficient sqrt(S/2) for S binary sources.
        center = np.full(SCHEDULE_PERIOD, np.sqrt(len(net.sources) / 2.))
        mean = np.column_stack((center, (2 * split_mean - 1) / np.sqrt(2)))
        raw = mean[:, :, None] * mean[:, None, :]
        diagonal = np.arange(1, mean.shape[1])
        raw[:, diagonal, diagonal] += 2 * split_variance
        return XingInputSchedule(split_mean * concentration, mean, raw, (1. - split_mean) * concentration)

    rng = np.random.default_rng(DESIGN_SEED)
    concentration = np.exp(rng.uniform(np.log(.5), np.log(5.), (SCHEDULE_PERIOD, len(net.sizes))))
    means = []
    for size in net.sizes:
        # Reserve at least half the simplex mass for time-varying excitation.
        floor = min(.1, .5 / size)
        draws = rng.dirichlet(np.ones(size), SCHEDULE_PERIOD)
        means.append(floor + (1. - floor * size) * draws)
    mean = np.concatenate(means, axis=1)
    raw = mean[:, :, None] * mean[:, None, :]
    alpha = np.empty_like(mean)
    for source, group in enumerate(_source_groups(net.sizes)):
        mu = mean[:, group]
        alpha[:, group] = mu * concentration[:, source, None]
        covariance = (np.eye(len(group)) * mu[:, None, :] - mu[:, :, None] * mu[:, None, :])
        raw[:, group[:, None], group] += covariance / (1. + concentration[:, source, None, None])
    return XingInputSchedule(alpha, mean, raw)


def replicate_seeds(first_seeds, trajectories):
    """Keep the original path and derive reproducible streams for the other replicates."""
    result = np.empty((len(first_seeds), trajectories), dtype=np.uint64)
    result[:, 0] = first_seeds
    for i, seed in enumerate(first_seeds):
        for replicate in range(1, trajectories):
            sequence = np.random.SeedSequence([int(seed), replicate])
            result[i, replicate] = sequence.generate_state(1, dtype=np.uint64)[0]
    return result


def generate_open_loop(system, initial, plant_seeds, input_seeds, steps, *,
                       schedule=None, draw_horizon=None):
    """Generate N independent paths from a common initial state and input law.

    One pair of seeds represents one trajectory. The plant stream uses the
    same child as adaptive training. The other child is for MPC exploration.
    Return the actual disturbances so the oracle can replay each path.
    For a scalar shock stream followed by the demand draws, draw_horizon
    fixes the start of the demand stream even when only fitting a prefix.
    """
    net = system.config
    plant_seeds = np.atleast_1d(plant_seeds)
    input_seeds = np.atleast_1d(input_seeds)
    if plant_seeds.ndim != 1 or not len(plant_seeds) or input_seeds.shape != plant_seeds.shape:
        raise ValueError("Expected one plant seed and one input seed per trajectory.")
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("The number of steps per trajectory must be positive.")
    if draw_horizon is None:
        draw_horizon = steps
    if not isinstance(draw_horizon, (int, np.integer)) or draw_horizon < steps:
        raise ValueError("The disturbance horizon must cover all trajectory steps.")
    if schedule is None:
        schedule = input_schedule(net)
    if net.box_inputs != (schedule.beta is not None):
        raise ValueError("The input schedule does not match the split coordinates.")
    period = len(schedule.mean)
    dimension = net.observable_input_basis.shape[1] if net.box_inputs else len(net.source)
    parameters = (schedule.alpha, schedule.beta) if net.box_inputs else (schedule.alpha,)
    if (not period or schedule.mean.shape != (period, dimension)
            or schedule.raw.shape != (period, dimension, dimension)
            or not np.isfinite(schedule.mean).all() or not np.isfinite(schedule.raw).all()
            or any(p.shape != (period, net.plan_width) or not np.isfinite(p).all()
                   or np.any(p <= 0.) for p in parameters)):
        raise ValueError("Invalid input schedule dimensions, moments or distribution parameters.")
    phase = np.arange(steps) % len(schedule.mean)
    alpha = schedule.alpha[phase]
    groups = _source_groups(net.sizes) if not net.box_inputs else ()
    paths, controls, disturbances = [], [], []
    for seed, input_seed in zip(plant_seeds, input_seeds, strict=True):
        if net.box_inputs:
            rng = np.random.Generator(np.random.PCG64(input_seed))
            splits = rng.beta(alpha, schedule.beta[phase])
        else:
            # Preserve the common Gamma draw before normalizing each source.
            rng = np.random.default_rng(input_seed)
            gamma = rng.gamma(alpha)
            splits = np.empty_like(gamma)
            for group in groups:
                values = gamma[:, group]
                totals = values.sum(axis=1)
                # With very small concentrations, an entire Gamma vector can
                # underflow. Redraw only those vectors with a stable sampler.
                for t in np.flatnonzero(totals == 0.):
                    values[t] = rng.dirichlet(alpha[t, group])
                    totals[t] = values[t].sum()
                splits[:, group] = values / totals[:, None]
        if not np.isfinite(splits).all():
            raise ArithmeticError("Nonfinite open-loop split.")
        plant_seed = np.random.SeedSequence(int(seed)).spawn(2)[0]
        draws = system.draws(plant_seed, draw_horizon)
        if steps < draw_horizon:
            draws = tuple(field[:steps].copy() for field in draws)
        paths.append(system.open_loop(initial, splits, draws))
        controls.append(splits)
        disturbances.append(draws)
    return OpenLoopData(np.stack(paths), np.stack(controls), tuple(disturbances),
                        schedule.mean[phase], schedule.raw[phase])


@dataclass(frozen=True)
class XingFit:
    """Projected raw moment in physical coefficient order, with state entries first."""

    state_matrix: np.ndarray
    demands: np.ndarray
    mean: np.ndarray
    raw_moment: np.ndarray
    # Small reduced-input problems also expose independent noise maps for checks.
    state_noise: np.ndarray | None
    demand_noise: np.ndarray | None


def mean_products(paths, rows=None, cols=None):
    """Average products at each time, keeping the trajectory axis separate from time.

    With no index pair, form all raw state moments. The indexed form computes
    just the monomials needed by a block of output pairs on the large network.
    """
    if rows is None:
        return np.einsum("rti,rtj->tij", paths, paths) / len(paths)
    total = paths[0][:, rows] * paths[0][:, cols]
    for trajectory in paths[1:]:
        total += trajectory[:, rows] * trajectory[:, cols]
    return total / len(paths)


@dataclass(frozen=True)
class MeanDesign:
    """The last columns of the regression are the physical source means."""

    design: np.ndarray
    target: np.ndarray
    mean_solver: ConservingMeanSolver
    inverse_scale: np.ndarray | None = None
    use_augmented_design: bool = False


def xing_solver(net, mode=None):
    """Construct a solver for one initial state, reusable across budgets."""
    if mode is None:
        mode = "dense" if net.use_dense else "sparse"
    return XingSolver(net, mode)


def fit_xing_mals(states, input_mean, input_raw, *, ridge, budget=None,
                  solver=None, net=None, mode=None) -> XingFit:
    """Fit one model from a total transition budget shared equally by N paths.

    Pass net and mode for a single fit or reuse xing_solver(net, mode)
    with the solver argument to share precomputed maps across prefixes.
    states has shape (N, T+1, n). The common input schedule has shapes
    (T, m) and (T, m, m) in the network's own input coordinates. Its raw
    moments are specified by the input law. Only the requested prefix is used.
    Omitting budget uses all N*T transitions. The ridge applies to each stage's
    sum of time-aligned residuals.
    """
    if solver is None:
        if net is None:
            raise ValueError("Supply a network configuration or a prepared Xing solver.")
        solver = xing_solver(net, mode=mode)
    elif net is not None or (mode is not None and mode != solver.mode):
        raise ValueError("A prepared solver already determines the network and mode.")
    paths = np.asarray(states, dtype=float)
    nu = np.asarray(input_mean, dtype=float)
    moment = np.asarray(input_raw, dtype=float)
    if paths.ndim != 3 or len(paths) == 0 or paths.shape[2] != solver.n:
        raise ValueError("Expected aligned trajectories of shape (N, T+1, n).")
    if budget is None:
        budget = len(paths) * (paths.shape[1] - 1)
    if not isinstance(budget, (int, np.integer)) or budget <= 0 or budget % len(paths):
        raise ValueError("The transition budget must split evenly across the trajectories.")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Both Xing stages require a finite positive ridge weight.")
    steps = int(budget) // len(paths)
    m = solver.input_count
    if (paths.shape[1] <= steps or nu.ndim != 2 or nu.shape[1] != m or len(nu) < steps
            or moment.ndim != 3 or moment.shape[1:] != (m, m) or len(moment) < steps):
        raise ValueError("Insufficient transitions or incompatible scheduled input moments.")
    paths, nu, moment = paths[:, :steps + 1], nu[:steps], moment[:steps]
    if not all(np.isfinite(x).all() for x in (paths, nu, moment)):
        raise ValueError("State trajectories and input moments must be finite.")

    # Stage 1. Average only across aligned replicates and impose conservation.
    state_mean = paths.mean(axis=0)
    system = solver.mean_design(state_mean, nu)
    p = len(solver.state_rows)
    width = p + solver.source_count
    design, target = system.design, system.target
    if (design.ndim != 2 or design.shape != (len(target), width)
            or target.ndim != 1 or system.mean_solver.width != width):
        raise ValueError("The first regression must include every state and demand coefficient.")

    # Minimize ||D theta - y||^2 + ridge ||theta||^2 over theta >= 0,
    # C theta = 1. The demand columns have lower bounds but no
    # unit-sum constraint. Scale the weighted conservation rows only after
    # adding the ridge in physical coordinates.
    scale = np.ones(width) if system.inverse_scale is None else system.inverse_scale
    gram = design.T @ design + ridge * np.eye(width)
    rhs = design.T @ target
    least_squares = None
    if system.use_augmented_design:
        # Give ADMM the equivalent augmented design for its spectral update.
        augmented = np.vstack((design, np.sqrt(ridge) * np.eye(width)))
        least_squares = augmented * scale, np.r_[target, np.zeros(width)]
        del augmented
    solution = system.mean_solver.solve(
        gram * scale[:, None] * scale, rhs * scale, least_squares=least_squares,
    )
    del system, design, target, least_squares
    theta = solution * scale
    if not np.isfinite(theta).all() or np.any(theta < 0.):
        raise ArithmeticError("Xing state and source means must all be finite and nonnegative.")
    matrix = np.zeros((solver.n, solver.n))
    matrix[solver.state_rows, solver.state_cols] = theta[:p]
    demands = theta[p:]

    # C is the normalized state-only constraint matrix for Y_A A S_A = Z_A.
    # Source means are nonnegative but are not part of any column sum.
    np.testing.assert_allclose(solver.constraints @ theta[:p], 1., rtol=0., atol=2.e-10)

    # Stage 2. Penalize the raw moment operator with the first-stage means fixed.
    cov_a, cov_b, op_a, op_b = solver.fit_covariances(
        paths, state_mean, nu, moment, matrix, demands, ridge=ridge,
    )
    if cov_a.shape != (p, p) or cov_b.shape != (len(demands), len(demands)):
        raise ValueError("Unexpected dimensions for the projected covariance blocks.")

    # The state deviations lie in ker(C) for both numerical modes.
    np.testing.assert_allclose(solver.constraints @ cov_a, 0., rtol=0., atol=2.e-9)

    # The cross-covariance vanishes. The raw cross block keeps the mean product.
    raw = np.outer(theta, theta)
    raw[:p, :p] += cov_a
    raw[p:, p:] += cov_b
    if not np.isfinite(raw).all():
        raise ArithmeticError("Nonfinite projected Xing moment.")
    return XingFit(matrix, demands, theta, raw, op_a, op_b)


@dataclass(frozen=True)
class _PairDesign:
    rows: np.ndarray
    cols: np.ndarray
    monomials: np.ndarray
    left: np.ndarray
    right: np.ndarray
    positions: np.ndarray
    multiplicity: np.ndarray
    entry: bool


class XingSolver:
    """Mean and covariance coordinates from one validated NetworkConfig."""

    def __init__(self, net, mode):
        if mode not in ("dense", "sparse"):
            raise ValueError("Xing mode must be dense or sparse.")
        self.mode = mode
        self.n = net.n
        self.source_count = len(net.sources)
        self.entry_rows = net.entry_rows
        self.entry_sources = net.source
        self.entry_index = {row: j for j, row in enumerate(net.entry_rows)}
        self.support = net.coefficient_support
        self.state_rows, self.state_cols = np.asarray(net.pairs, dtype=int).T
        self.state_count = len(self.state_rows)
        self.width = self.state_count + self.source_count
        self.mono_i, self.mono_j = np.triu_indices(self.n)
        self.row_indices = tuple(np.flatnonzero(self.state_rows == row) for row in range(self.n))

        # Y_A A S_A = Z_A acts only on state coefficients. ADMM works with unit
        # column sums after the ridge has been added in physical coordinates.
        self.constraints = conservation_matrix(net)[:, :self.state_count]
        self.groups, self.inverse_scale = conservation_scaling(net)

        # Full split schedules still use physical coordinates for the regression.
        self.box_inputs = net.box_inputs
        self.coordinates = net.observable_input_basis if net.box_inputs else np.eye(len(net.source))
        self.input_projector = net.input_projector
        self.input_count = self.coordinates.shape[1]

    @cached_property
    def mean_solver(self):
        return ConservingMeanSolver(self.groups, self.width)

    def input_matrix(self, demands):
        """Map the scheduled coordinates to state inflows with shared demands."""
        matrix = np.zeros((self.n, self.input_count))
        matrix[self.entry_rows] = demands[self.entry_sources, None] * self.coordinates
        return matrix

    @cached_property
    def dense_maps(self):
        return _DenseMaps(self)

    def _explicit_maps_fit(self, steps):
        """Check dimensions before allocating the joint dense covariance design."""
        if not self.box_inputs:
            return False
        def width(n):
            return n * (n + 1) // 2
        nx = width(self.n)
        nu = width(self.input_count)
        columns = width(self.state_count) + width(self.source_count)
        # Include one state and one input operator block for the ridge.
        return nx * (steps + nx + nu) * columns <= _MAX_DESIGN_ELEMENTS

    def mean_design(self, state_mean, input_mean):
        if self.mode == "dense" and self._explicit_maps_fit(len(input_mean)):
            maps = self.dense_maps
            a = np.einsum("aij,tj->tia", maps.state_directions, state_mean[:-1])
            b = np.einsum("bij,tj->tib", maps.demand_directions, input_mean)
            design = np.concatenate((a, b), axis=2).reshape(-1, self.width)
            return MeanDesign(design, state_mean[1:].ravel(), self.mean_solver, self.inverse_scale)

        inputs = input_mean @ self.coordinates.T if self.box_inputs else input_mean
        current, observed = state_mean[:-1], state_mean[1:]
        compressed = (self.mode == "sparse" or
                      len(current) * self.n * (self.width + 1) > _MAX_DESIGN_ELEMENTS)
        if compressed:
            pieces = []
        else:
            system = np.zeros((len(current) * self.n, self.width + 1))
        for row, ids in enumerate(self.row_indices):
            design = current[:, self.state_cols[ids]]
            if row in self.entry_index:
                entry = self.entry_index[row]
                ids = np.r_[ids, self.state_count + self.entry_sources[entry]]
                design = np.column_stack((design, inputs[:, entry]))
            # Sparse mode only retains the triangular factor for each output.
            reduced = np.column_stack((design, observed[:, row]))
            if compressed:
                reduced = np.linalg.qr(reduced, mode="r")
                local = np.zeros((len(reduced), self.width + 1))
                pieces.append(local)
            else:
                local = system[row * len(current):(row + 1) * len(current)]
            local[:, ids], local[:, -1] = reduced[:, :-1], reduced[:, -1]
        if compressed:
            system = np.concatenate(pieces, axis=0)
        # Use a fresh ADMM state for the compressed regressions, as in the
        # original paired experiment. The dense solver can warm start.
        solver = ConservingMeanSolver(self.groups, self.width) if compressed else self.mean_solver
        return MeanDesign(system[:, :-1], system[:, -1], solver, self.inverse_scale, compressed)

    def fit_covariances(self, paths, state_mean, input_mean, input_raw, matrix, demands, *, ridge):
        explicit = self._explicit_maps_fit(len(input_mean))
        if self.mode == "dense" and explicit:
            return self.dense_maps.fit(paths, state_mean, input_mean, input_raw, matrix, demands, ridge)

        if self.box_inputs:
            input_mean = input_mean @ self.coordinates.T
            input_raw = self.coordinates @ input_raw @ self.coordinates.T
        a, b = self._pair_regression(paths, input_mean, input_raw, matrix, demands, ridge)
        # If conservation fixes every entry there is no free covariance direction.
        cov_a = (self.state_projector.project(a) if self.state_count > len(self.groups)
                 else np.zeros_like(a))
        cov_b = self.demand_projector.project(b)
        if explicit:
            # The reduced MPC compares the fitted dense moment operators
            # with the covariance representation as an independent check.
            op_a, op_b = self.dense_maps.operators(cov_a, cov_b)
            return cov_a, cov_b, op_a, op_b
        return cov_a, cov_b, None, None

    @cached_property
    def demand_projector(self):
        return DemandCovarianceProjection(self.entry_rows, self.entry_sources, self.input_projector)

    @cached_property
    def state_projector(self):
        # Disjoint column groups give an orthonormal basis for the weighted
        # conservation nullspace, with the unregulated entries first.
        free = np.flatnonzero(~np.any(self.constraints, axis=0))
        tangent = np.zeros((self.state_count, self.state_count - len(self.groups)))
        tangent[free, np.arange(len(free))] = 1.
        offset = len(free)
        for row, group in zip(self.constraints, self.groups):
            block = null_space(row[None, group])
            tangent[group, offset:offset + block.shape[1]] = block
            offset += block.shape[1]
        return ConservingStateCovarianceProjection(
            self.state_rows, self.state_cols, self.n, csr_matrix(tangent))

    @cached_property
    def pair_designs(self):
        """Group output pairs that share a regression shape."""
        mono_index = np.zeros((self.n, self.n), dtype=int)
        mono_index[self.mono_i, self.mono_j] = mono_index[self.mono_j, self.mono_i] = np.arange(len(self.mono_i))
        groups = {}
        for i in range(self.n):
            for j in range(i, self.n):
                left, right = self.row_indices[i], self.row_indices[j]
                covariance_row = np.repeat(left, len(right))
                covariance_col = np.tile(right, len(left))
                monomials = mono_index[self.state_cols[covariance_row], self.state_cols[covariance_col]]
                unique, positions, counts = np.unique(monomials, return_inverse=True, return_counts=True)
                entry = i in self.entry_index and j in self.entry_index
                key = len(unique), len(covariance_row), entry
                groups.setdefault(key, []).append((i, j, unique, covariance_row,
                                                   covariance_col, positions, counts[positions]))
        return tuple(_PairDesign(*(np.stack(items) for items in zip(*group)), key[-1])
                     for key, group in groups.items())

    def _pair_regression(self, paths, input_mean, input_raw, matrix, demands, ridge):
        """Accumulate raw moment products in blocks of output pairs."""
        current, observed = paths[:, :-1], paths[:, 1:]
        designs = self.pair_designs
        store_full = self.mode == "dense" and paths.shape[1] * self.n**2 <= _MAX_DESIGN_ELEMENTS
        if store_full:
            # Keep all second products, but solve in output blocks. A single
            # global covariance design can be prohibitively large.
            full = mean_products(paths)
            monomials = full[:-1, self.mono_i, self.mono_j].T
        else:
            monomials = mean_products(current, self.mono_i, self.mono_j).T.copy()
        predictions = current @ matrix.T
        entry_means = demands[self.entry_sources]
        predictions[..., self.entry_rows] += input_mean * entry_means
        input_covariance = input_raw - input_mean[:, :, None] * input_mean[:, None, :]
        input_covariance *= entry_means[:, None] * entry_means

        if store_full:
            predicted = mean_products(predictions)

        state_cov = np.zeros((self.state_count, self.state_count))
        demand_score = np.zeros(self.source_count**2)
        demand_info = np.zeros_like(demand_score)
        if ridge:
            # Count each source pair once, using the demand operator norm on
            # the feasible input space, the same norm used for reported errors.
            projection = self.demand_projector
            i, j = projection.first, projection.second
            keys = self.source_count * i + j
            weights = ridge * (projection.factors * projection.weights)**2
            demand_info[keys] = weights
            demand_score[keys] = -weights * demands[i] * demands[j]
            state_coefficients = matrix[self.state_rows, self.state_cols]
        entry_regressions = []
        for pairs in designs:
            row_size = len(input_mean) * (pairs.monomials.shape[1] + 2)
            block = max(1, min(128, _MAX_DESIGN_ELEMENTS // row_size))
            for start in range(0, len(pairs.rows), block):
                cut = slice(start, start + block)
                rows, cols = pairs.rows[cut], pairs.cols[cut]
                design = monomials[pairs.monomials[cut]].swapaxes(-1, -2)
                if store_full:
                    observed_raw = full[1:, rows, cols]
                    predicted_raw = predicted[:, rows, cols]
                else:
                    observed_raw = mean_products(observed, rows, cols)
                    predicted_raw = mean_products(predictions, rows, cols)
                response = (observed_raw - predicted_raw).T
                penalty = None
                if ridge:
                    # An off-diagonal monomial x_p*x_q contributes half its
                    # squared coefficient to the symmetric input-matrix norm.
                    indices = pairs.monomials[cut]
                    diagonal = self.mono_i[indices] == self.mono_j[indices]
                    scale = np.sqrt(ridge * np.where(diagonal, 1., .5))
                    coefficient_products = state_coefficients[pairs.left[cut]] * state_coefficients[pairs.right[cut]]
                    fixed = np.zeros_like(scale)
                    np.add.at(fixed, (np.arange(len(rows))[:, None], pairs.positions[cut]), coefficient_products)
                    penalty = scale, fixed
                if pairs.entry:
                    i = np.array([self.entry_index[row] for row in rows])
                    j = np.array([self.entry_index[col] for col in cols])
                    response -= input_covariance[:, i, j].T
                    two_rhs = np.stack((response, input_raw[:, i, j].T), axis=2)
                    coefficients, residual = _batched_lstsq(design, two_rhs, penalty=penalty)
                    source_i, source_j = self.entry_sources[i], self.entry_sources[j]
                    key = self.source_count * np.minimum(source_i, source_j) + np.maximum(source_i, source_j)
                    # Squared output-svec weights preserve the Frobenius LS norm.
                    weight = np.where(rows == cols, 1., 2.)
                    np.add.at(demand_score, key, weight * np.sum(residual[:, :, 0] * residual[:, :, 1], axis=1))
                    np.add.at(demand_info, key, weight * np.sum(residual[:, :, 1]**2, axis=1))
                    entry_regressions.append((pairs, cut, coefficients, key))
                else:
                    coefficients, _ = _batched_lstsq(design, response[:, :, None], penalty=penalty)
                    self._store_group(state_cov, pairs, cut, coefficients[:, :, 0])

        demand = np.divide(demand_score, demand_info, out=np.zeros_like(demand_score), where=demand_info > 0.)
        for pairs, cut, coefficients, key in entry_regressions:
            self._store_group(state_cov, pairs, cut, coefficients[:, :, 0] - coefficients[:, :, 1] * demand[key, None])
        demand_cov = demand.reshape(self.source_count, self.source_count)
        return state_cov, demand_cov + np.triu(demand_cov, 1).T

    @staticmethod
    def _store_group(covariance, pairs, cut, coefficients):
        # Equal shares represent a monomial with multiple contributing coordinates.
        values = np.take_along_axis(coefficients, pairs.positions[cut], axis=1) / pairs.multiplicity[cut]
        left, right = pairs.left[cut], pairs.right[cut]
        covariance[left, right] = covariance[right, left] = values


def _batched_lstsq(design, rhs, *, penalty=None):
    """Least squares with rank detection on a compact QR factorization."""
    width = design.shape[-1]
    reduced = np.linalg.qr(np.concatenate((design, rhs), axis=-1), mode="r")
    if penalty is not None:
        scale, fixed = penalty
        # The unknown is covariance. The raw moment adds the mean product.
        # A second RHS represents a shared demand regressor and has zero
        # contribution in these state-penalty rows.
        prior = np.zeros((len(design), width, reduced.shape[-1]))
        index = np.arange(width)
        prior[:, index, index] = scale
        prior[:, :, width] = -scale * fixed
        reduced = np.linalg.qr(np.concatenate((reduced, prior), axis=1), mode="r")
    matrix, response = reduced[:, :, :width], reduced[:, :, width:]
    u, sigma, vh = np.linalg.svd(matrix, full_matrices=False)
    tolerance = np.finfo(float).eps * max(design.shape[-2:]) * sigma[:, :1]
    inverse = np.divide(1., sigma, out=np.zeros_like(sigma), where=sigma > tolerance)
    coefficients = vh.swapaxes(-1, -2) @ (inverse[:, :, None] * (u.swapaxes(-1, -2) @ response))
    return coefficients, response - matrix @ coefficients


def _weights(left, right):
    return np.where(left == right, 1., np.sqrt(2.))


class _GroupedCovarianceProjection:
    """Project in the Frobenius norm of the moment operator.

    Each orthonormal covariance coordinate contributes to one operator
    coordinate. Groups record which covariance coordinates contribute to the
    same entry, and may also compress orthogonal operator coordinates.
    """

    def __init__(self, order, groups, factors):
        self.order = order
        self.first, self.second = np.triu_indices(order)
        self.weights = _weights(self.first, self.second)
        self.groups = groups
        self.factors = factors
        # The rows of the compressed map are orthogonal.
        self.row_norm_squared = np.bincount(groups, weights=factors**2)
        if not np.all(self.row_norm_squared > 0.):
            raise ValueError("The compressed moment operator has an empty coordinate.")
        self.lipschitz = float(np.max(self.row_norm_squared))
        self.identity = (self.first == self.second).astype(float)
        dual_shift = self._forward(self.identity) / self.row_norm_squared
        if not np.allclose(self._adjoint(dual_shift), self.identity, atol=1e-14):
            raise ValueError("The operator adjoint must represent an identity shift.")
        self.shift_norm_squared = float(dual_shift @ dual_shift)

    def _forward(self, vector):
        return np.bincount(self.groups, weights=self.factors * vector,
                           minlength=len(self.row_norm_squared))

    def _adjoint(self, vector):
        return self.factors * vector[self.groups]

    def _pack(self, matrix):
        return self.weights * matrix[self.first, self.second]

    def _unpack(self, vector):
        matrix = np.empty((self.order, self.order))
        values = vector / self.weights
        matrix[self.first, self.second] = matrix[self.second, self.first] = values
        return matrix

    def _psd(self, vector):
        matrix = self._unpack(vector)
        values, vectors = eigh(matrix, check_finite=False, driver="evd")
        if values[0] >= 0.:
            return vector
        positive = values > 0.
        vectors = vectors[:, positive]
        return self._pack((vectors * values[positive]) @ vectors.T)

    def operator(self, covariance):
        """Return the independent, norm-preserving moment-operator coordinates."""
        return self._forward(self._pack(covariance))

    def _minimum_adjoint_eigenvalue(self, vector):
        return eigh(self._unpack(vector), eigvals_only=True, check_finite=False,
                    subset_by_index=(0, 0))[0]

    def project(self, raw_covariance, *, tolerance=1.e-9, max_iterations=20_000):
        """Return a PSD covariance representing the nearest feasible operator."""
        raw = np.asarray(raw_covariance, dtype=float)
        if (raw.shape != (self.order, self.order) or not np.isfinite(raw).all()
                or not np.allclose(raw, raw.T, rtol=1.e-12, atol=1.e-12)):
            raise ValueError("Expected a finite symmetric noise covariance.")
        if not np.isfinite(tolerance) or tolerance <= 0. or max_iterations < 1:
            raise ValueError("Invalid covariance projection tolerance or iteration limit.")
        target = self.operator(raw)
        scale = max(1., np.linalg.norm(target))
        target /= scale
        estimate = self._psd(self._adjoint(target / self.row_norm_squared))
        extrapolated = estimate
        momentum = 1.
        for iteration in range(max_iterations):
            residual = self._forward(extrapolated) - target
            candidate = self._psd(extrapolated - self._adjoint(residual) / self.lipschitz)
            if iteration % 20 == 0 or iteration == max_iterations - 1:
                residual = self._forward(candidate) - target
                adjoint_residual = self._adjoint(residual)
                minimum = self._minimum_adjoint_eigenvalue(adjoint_residual)
                margin = 100. * np.finfo(float).eps * max(1., np.linalg.norm(adjoint_residual))
                shift = max(0., margin - minimum)
                # Adding the identity shift to the operator residual gives a
                # dual-feasible residual, since its adjoint shifts by shift*I.
                gap = (.5 * shift**2 * self.shift_norm_squared
                       + candidate @ (adjoint_residual + shift * self.identity))
                if gap <= tolerance:
                    return scale * self._unpack(candidate)
            new_momentum = (1. + np.sqrt(1. + 4. * momentum**2)) / 2.
            extrapolated = candidate + ((momentum - 1.) / new_momentum) * (candidate - estimate)
            estimate, momentum = candidate, new_momentum
        raise RuntimeError(f"Covariance projection did not reach its duality-gap tolerance ({gap:g}).")


class StateCovarianceProjection(_GroupedCovarianceProjection):
    """PSD projection for covariance of the allowed state-matrix entries."""

    def __init__(self, rows, cols, n_state):
        rows, cols = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
        if (rows.ndim != 1 or rows.shape != cols.shape or not len(rows)
                or np.any((rows < 0) | (rows >= n_state) | (cols < 0) | (cols >= n_state))
                or len(np.unique(rows * n_state + cols)) != len(rows)):
            raise ValueError("Expected distinct, valid locations for the state support.")
        a, b = np.triu_indices(len(rows))
        row1, row2 = np.minimum(rows[a], rows[b]), np.maximum(rows[a], rows[b])
        col1, col2 = np.minimum(cols[a], cols[b]), np.maximum(cols[a], cols[b])
        keys = ((row1 * n_state + row2) * n_state + col1) * n_state + col2
        _, groups = np.unique(keys, return_inverse=True)
        multiplicity = 1. + ((row1 == row2) & (a != b))
        factors = multiplicity * _weights(row1, row2) / (_weights(col1, col2) * _weights(a, b))
        super().__init__(len(rows), groups, factors)


class ConservingStateCovarianceProjection(StateCovarianceProjection):
    """Project an operator onto PSD state covariance supported on a nullspace."""

    def __init__(self, rows, cols, n_state, tangent):
        super().__init__(rows, cols, n_state)
        self.tangent = tangent.tocsr()
        self.tangent_transpose = self.tangent.T.tocsr()

    def _restricted(self, vector):
        matrix = self._unpack(vector)
        return self.tangent_transpose @ (self.tangent_transpose @ matrix).T

    def _psd(self, vector):
        values, vectors = eigh(self._restricted(vector), check_finite=False, driver="evd")
        positive = values > 0.
        root = self.tangent @ (vectors[:, positive] * np.sqrt(values[positive]))
        return self._pack(root @ root.T)

    def _minimum_adjoint_eigenvalue(self, vector):
        return eigh(self._restricted(vector), eigvals_only=True, check_finite=False,
                    subset_by_index=(0, 0))[0]


class DemandCovarianceProjection(_GroupedCovarianceProjection):
    """PSD projection with one demand coefficient per source simplex."""

    def __init__(self, entry_rows, entry_sources, input_projector):
        rows, sources = np.asarray(entry_rows, dtype=int), np.asarray(entry_sources, dtype=int)
        projector = np.asarray(input_projector, dtype=float)
        if (rows.ndim != 1 or rows.shape != sources.shape or len(rows) < 1
                or len(np.unique(rows)) != len(rows) or projector.shape != (len(rows), len(rows))):
            raise ValueError("Expected distinct entry rows and a matching input projector.")
        n_sources = len(np.unique(sources))
        if not np.array_equal(np.unique(sources), np.arange(n_sources)):
            raise ValueError("Source indices must be contiguous and start at zero.")
        src1, src2 = np.triu_indices(n_sources)
        index = np.empty((n_sources, n_sources), dtype=int)
        index[src1, src2] = index[src2, src1] = np.arange(len(src1))
        e, f = np.triu_indices(len(rows))
        i, j = sources[e], sources[f]
        # For entry pair (e,f), the input-direction norm is the Frobenius
        # norm of sym(O[e,:].T @ O[f,:]) with projector = O @ O.T.
        proj_diag = np.diag(projector)
        direction_norm_squared = (proj_diag[e] * proj_diag[f] + projector[e, f]**2) / 2.
        weights_squared = direction_norm_squared * (_weights(e, f) / _weights(i, j))**2
        metric = np.bincount(index[i, j], weights=weights_squared, minlength=len(src1))
        super().__init__(n_sources, np.arange(len(src1)), np.sqrt(metric))


class TopologyProjection:
    """Find the nearest operator with a PSD covariance on the allowed support."""

    def __init__(self, matrix, covariance_order, operator_shape):
        self.operator_shape = tuple(operator_shape)
        self.covariance_order = covariance_order
        if covariance_order < 1:
            raise ValueError("Covariance order must be positive")
        basis = symmetric_basis(covariance_order)
        self.flat_basis = basis.reshape(len(basis), -1)
        self.matrix = np.asarray(matrix, dtype=float)
        if (self.matrix.shape != (np.prod(self.operator_shape), len(basis))
                or not np.isfinite(self.matrix).all()):
            raise ValueError("Invalid topology-restricted covariance-to-operator map")

        self.normal = self.matrix.T @ self.matrix
        self.lipschitz = np.linalg.eigvalsh(self.normal)[-1]
        self.pseudoinverse = np.linalg.pinv(self.matrix)
        identity = self.flat_basis @ np.eye(covariance_order).ravel()
        # The dense support maps admit a dual shift whose adjoint
        # is the identity. Check the actual minimum eigenvalue for the
        # feasible dual certificate used in project().
        self.dual_shift = self.pseudoinverse.T @ identity
        shift_matrix = self._unpack(self.matrix.T @ self.dual_shift)
        self.shift_floor = np.linalg.eigvalsh(shift_matrix)[0]
        if self.shift_floor <= 0:
            raise ValueError("The operator map requires a positive-definite dual shift")

    def _unpack(self, coordinates):
        return (coordinates @ self.flat_basis).reshape((self.covariance_order,) * 2)

    @staticmethod
    def clip(covariance):
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        return (eigenvectors * np.maximum(0.0, eigenvalues)) @ eigenvectors.T

    def _psd_coordinates(self, coordinates):
        covariance = self.clip(self._unpack(coordinates))
        return self.flat_basis @ covariance.ravel()

    def project(self, raw, *, tolerance=1e-9, max_iterations=20000):
        """Return the projected operator, its distance, and a PSD covariance."""
        raw = np.asarray(raw, dtype=float)
        if raw.shape != self.operator_shape or not np.isfinite(raw).all():
            raise ValueError("Invalid raw noise operator")
        if not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
            raise ValueError("Projection tolerance and iteration limit must be positive")

        target = raw.ravel()
        data = self.matrix.T @ target
        coordinates = self._psd_coordinates(self.pseudoinverse @ target)
        extrapolated = coordinates
        momentum = 1.0
        threshold = tolerance * max(1.0, np.linalg.norm(target)**2)
        for iteration in range(max_iterations):
            gradient = self.normal @ extrapolated - data
            next_coordinates = self._psd_coordinates(extrapolated - gradient / self.lipschitz)

            if iteration % 20 == 0 or iteration == max_iterations - 1:
                projected = self.matrix @ next_coordinates
                residual = projected - target
                adjoint_residual = self.matrix.T @ residual
                minimum = np.linalg.eigvalsh(self._unpack(adjoint_residual))[0]
                margin = 100 * np.finfo(float).eps * max(1.0, np.linalg.norm(adjoint_residual))
                shift = max(0.0, margin - minimum) / self.shift_floor
                dual_change = shift * self.dual_shift
                # The dual variable is residual + dual_change. Its adjoint
                # is PSD, so this gap bounds the objective suboptimality.
                gap = 0.5 * np.linalg.norm(dual_change)**2
                gap += next_coordinates @ (adjoint_residual + self.matrix.T @ dual_change)
                if gap <= threshold:
                    return projected.reshape(self.operator_shape), np.linalg.norm(residual), self._unpack(next_coordinates)

            next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
            extrapolated = next_coordinates + ((momentum - 1) / next_momentum) * (next_coordinates - coordinates)
            coordinates, momentum = next_coordinates, next_momentum

        raise RuntimeError(f"Topology covariance projection did not converge (duality gap {gap:g})")


def _noise_map(directions, output_basis, input_basis):
    """Map symmetric covariance coordinates to a row-major noise operator."""
    covariance_basis = symmetric_basis(len(directions))
    mapping = np.einsum(
        "rij,aip,bjq,spq,kab->rsk",
        output_basis,
        directions,
        directions,
        input_basis,
        covariance_basis,
        optimize=True,
    )
    return mapping.reshape(len(output_basis) * len(input_basis), len(covariance_basis))


class _DenseMaps:
    """Explicit moment operators in the reduced input basis."""

    def __init__(self, solver):
        n, m = solver.n, solver.input_count
        self.solver = solver
        self.state_basis = symmetric_basis(n)
        self.input_basis = symmetric_basis(m)
        self.state_coordinates = self.state_basis.reshape(len(self.state_basis), n*n)
        self.input_coordinates = self.input_basis.reshape(len(self.input_basis), m*m)
        self.state_directions = np.zeros((solver.state_count, n, n))
        self.state_directions[np.arange(solver.state_count), solver.state_rows, solver.state_cols] = 1.
        self.demand_directions = np.zeros((solver.source_count, n, m))
        self.demand_directions[solver.entry_sources, solver.entry_rows] = solver.coordinates
        self.map_a = _noise_map(self.state_directions, self.state_basis, self.state_basis)
        self.map_b = _noise_map(self.demand_directions, self.state_basis, self.input_basis)
        self.shape_a = len(self.state_basis), len(self.state_basis)
        self.shape_b = len(self.state_basis), len(self.input_basis)

    @cached_property
    def projectors(self):
        tangent = null_space(self.solver.constraints)
        directions = np.einsum("ak,aij->kij", tangent, self.state_directions)
        state = None
        if len(directions):
            matrix = _noise_map(directions, self.state_basis, self.state_basis)
            state = TopologyProjection(matrix, len(directions), self.shape_a)
        demand = TopologyProjection(self.map_b, self.solver.source_count, self.shape_b)
        return tangent, state, demand

    def operators(self, cov_a, cov_b):
        def apply(covariance, mapping, shape):
            coordinates = symmetric_basis(len(covariance)).reshape(mapping.shape[1], -1)
            return (mapping @ (coordinates @ covariance.ravel())).reshape(shape)
        return apply(cov_a, self.map_a, self.shape_a), apply(cov_b, self.map_b, self.shape_b)

    def fit(self, paths, state_mean, input_mean, input_raw, matrix, demands, ridge):
        a, b = matrix, self.solver.input_matrix(demands)
        steps = len(input_mean)
        state_raw = mean_products(paths)
        state_features = state_raw[:-1].reshape(steps, -1) @ self.state_coordinates.T
        input_features = input_raw.reshape(steps, -1) @ self.input_coordinates.T
        a_design = np.einsum("rsk,ts->trk", self.map_a.reshape(*self.shape_a, -1), state_features)
        b_design = np.einsum("rsk,ts->trk", self.map_b.reshape(*self.shape_b, -1), input_features)
        design = np.concatenate((a_design, b_design), axis=2)
        cross = state_mean[:-1, :, None] * input_mean[:, None, :]
        nominal_cross = a @ cross @ b.T
        nominal = a @ state_raw[:-1] @ a.T + b @ input_raw @ b.T
        nominal += nominal_cross + nominal_cross.swapaxes(1, 2)
        residual = (state_raw[1:] - nominal).reshape(steps, -1) @ self.state_coordinates.T

        # With fixed means, the ridge penalizes the full raw operator.
        offsets = []
        for mean, sym in ((a, self.state_basis), (b, self.input_basis)):
            mats = (mean @ sym @ mean.T).reshape(len(sym), -1)
            offsets.append((self.state_coordinates @ mats.T).ravel())
        penalty = block_diag(self.map_a, self.map_b)
        augmented = np.vstack((design.reshape(residual.size, -1), np.sqrt(ridge) * penalty))
        response = np.r_[residual.ravel(), -np.sqrt(ridge) * np.concatenate(offsets)]
        noise = np.linalg.lstsq(augmented, response, rcond=None)[0]
        split = self.map_a.shape[1]
        target_a = (self.map_a @ noise[:split]).reshape(self.shape_a)
        target_b = (self.map_b @ noise[split:]).reshape(self.shape_b)
        tangent, state, demand = self.projectors
        if state is None:
            op_a, covariance = np.zeros_like(target_a), np.zeros((0, 0))
        else:
            op_a, _, covariance = state.project(target_a)
        op_b, _, cov_b = demand.project(target_b)
        return tangent @ covariance @ tangent.T, cov_b, op_a, op_b
