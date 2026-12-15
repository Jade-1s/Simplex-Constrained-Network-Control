"""Five moment identification methods for network models.

All five methods use normalized observations in augmented tangent coordinates.
For (i) through (iii), observe transitions and call fit() at a chosen budget.
Sparse row maps enforce P and one demand coefficient per source. Methods (iv)
and (v) use covariance factorization and an adaptive subspace without these maps.
"""

from enum import Enum

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, null_space, solve_triangular, svd
from scipy.optimize import nnls
from scipy.sparse import csc_matrix, csr_matrix, eye, issparse
from scipy.sparse.linalg import splu

from moment_coordinates import (
    GlobalMomentFit, ReducedMomentFit, conservation_matrix, conservation_scaling,
    mean_structure, normalized_observations, reduced_operator_map, second_structure,
    symmetric_pairs,
)


MEAN_SOLVER_ID = "mean_admm_v1"


class IdentificationMode(str, Enum):
    """Identification method numbers are distinct from the paper's group labels."""

    MEAN_ONLY = "i"
    JOINT_BOTH = "ii"
    JOINT_TOPOLOGY = "iii"
    JOINT_CONSERVATION = "iv"
    JOINT_UNSTRUCTURED = "v"

    @property
    def paper_group(self):
        """The paper lists the conservation-only group before topology-only."""
        return {
            self.MEAN_ONLY: None,
            self.JOINT_BOTH: "i",
            self.JOINT_TOPOLOGY: "iii",
            self.JOINT_CONSERVATION: "ii",
            self.JOINT_UNSTRUCTURED: "iv",
        }[self]

    @property
    def conserve_flow(self):
        return self in (self.MEAN_ONLY, self.JOINT_BOTH, self.JOINT_CONSERVATION)


def make_estimator(net, mode, *, ridge=None, features=None, targets=None, device=None):
    """Construct a moment estimator from an explicit network configuration.

    The structured solvers use the same normalized first- and second-moment
    losses for training and replay. Only the lifted conservation equalities
    differ between (ii) and (iii). Modes (iv) and (v) both free the state
    entries and the individual demand coefficients. Pass normalized features and
    targets for one prefix and call solve_subspace(). A matching device
    can accelerate the larger network. The default uses NumPy in float64.
    """
    mode = IdentificationMode(mode)
    ridge = net.ridge if ridge is None else ridge
    if not np.isfinite(ridge) or ridge <= 0.:
        raise ValueError("The ridge parameter must be finite and positive.")
    if mode in (IdentificationMode.JOINT_CONSERVATION, IdentificationMode.JOINT_UNSTRUCTURED):
        from covariance_subspace import CovarianceSubspaceFit

        if features is None or targets is None:
            raise ValueError("Methods (iv) and (v) require normalized features and targets.")
        return CovarianceSubspaceFit(net, net.observable_basis, net.observable_mean_weight,
                                     features, targets, ridge, mode.conserve_flow, device)

    if features is not None or targets is not None or device is not None:
        raise ValueError("Use observe() for a topology-constrained fit.")
    return StructuredMomentEstimator(net, mode, ridge)


class StructuredMomentEstimator:
    """Accumulate one network's sufficient statistics and fit one ADMM model."""

    def __init__(self, net, mode, ridge):
        joint = mode != IdentificationMode.MEAN_ONLY
        self.net = net
        self.mode = mode
        self.samples = 0
        self.supports = (net.coefficient_support,)
        self.width = net.moment_count
        self.statistics = SparseMomentStatistics(net, ridge, joint=joint)

        self.mean_solver = self.solver = None
        if not joint:
            # Convert weighted conservation to disjoint unit sums *after*
            # forming both the regression and its ridge in physical units.
            groups, self.inverse_scale = conservation_scaling(net)
            self.mean_solver = ConservingMeanSolver(groups, self.width)
        else:
            # Problem scaling and target accuracy stay fixed if the user
            # switches numerical storage between sparse and dense.
            units = np.ones(self.width)
            units[len(net.pairs):] = 5. if net.small_problem else 10.
            # On a parallel-link network all columns can discharge externally.
            constraint = (FlowConservation(conservation_matrix(net), units)
                          if mode.conserve_flow and len(net.columns) else None)
            self.solver = JointMomentSolver(
                units, conservation=constraint, diagonal_first=net.box_inputs,
                absolute_tolerance=1.e-9 if net.small_problem else 2.e-6,
                relative_tolerance=1.e-7 if net.small_problem else 1.e-4,
                max_iterations=30000 if net.small_problem else 2500,
            )

    def observe(self, state, split, successor):
        self.statistics.observe(state, split, successor)
        self.samples += 1

    def observe_segment(self, states, splits):
        """Accumulate a trajectory prefix for the identification ablations."""
        count = len(splits)
        if (states.shape != (count + 1, self.net.n)
                or splits.shape != (count, self.net.plan_width)):
            raise ValueError("A segment needs a state at both ends of each split.")
        self.statistics.observe_segment(states, splits)
        self.samples += count

    def fit(self):
        if self.samples < 1:
            raise ValueError("At least one observed transition is required.")
        gram, rhs, second_gram, second_rhs = self.statistics.quadratics()
        if self.mean_solver is not None:
            scale = self.inverse_scale
            theta = self.mean_solver.solve(gram * scale[:, None] * scale, rhs * scale) * scale
            raw = None
        else:
            # Both backends assemble row-local statistics in the same coordinates.
            if self.net.use_dense:
                second_gram = second_gram.toarray()
            theta, raw = self.solver.solve(gram, rhs, second_gram, second_rhs, samples=self.samples)
        if self.net.box_inputs:
            return ReducedMomentFit(theta, self.net.reduced_basis, raw)
        matrix = np.zeros((1, self.net.n, self.net.n))
        rows, cols, index = self.supports[0]
        use = cols < self.net.n
        matrix[0, rows[use], cols[use]] = theta[index[use]]
        return GlobalMomentFit(matrix, np.ones((1, 1)), theta[None, len(self.net.pairs):],
                               self.supports, None if raw is None else raw[None])


def _svec_products(values, pairs):
    """Each column is one normalized observation."""
    left, right, weights = pairs
    return values[left] * values[right] * weights[:, None]


class SparseMomentStatistics:
    """Algorithm 1 sufficient statistics in augmented coordinates for any supported network."""

    def __init__(self, net, ridge, *, joint):
        self.net = net
        self.mean_blocks, self.first_indices, self.first_slots = mean_structure(net)
        # The first ridge is per physical parameter, including each shared demand once.
        self.first_gram = np.where(self.first_indices % (net.moment_count + 1) == 0,
                                   float(ridge), 0.)
        self.first_rhs = np.zeros(net.moment_count)
        self.structure = second_structure(net) if joint else None
        self.second_blocks, self.second_rhs_blocks = [], []
        if joint:
            # Reuse scatter workspaces across solves. Checkpoints contain only the
            # sufficient statistics, never this scratch space.
            self._gram_entries = np.empty(len(self.structure.gram_lookup))
            self._rhs_entries = np.empty(len(self.structure.parameter_rows))
            for block in self.structure.blocks:
                size = block.features.shape[1]
                self.second_blocks.append(np.broadcast_to(
                    ridge * np.eye(size), (len(block.outputs), size, size)).copy())
                self.second_rhs_blocks.append(np.zeros(block.features.shape))

    def observe(self, state, split, successor):
        f, y = normalized_observations(self.net, state, split, successor)
        self._accumulate(f[:, None], y[:, None])

    def observe_segment(self, states, splits):
        """Bound temporary storage while replaying long prefixes of a training path."""
        for start in range(0, len(splits), 256):
            stop = min(start + 256, len(splits))
            f, y = normalized_observations(self.net, states[start:stop], splits[start:stop],
                                           states[start + 1:stop + 1])
            self._accumulate(f.T, y.T)

    def _accumulate(self, f, y):
        # (31) Scatter only row-local products. Every occurrence of b_s has the same id.
        for block, slots in zip(self.mean_blocks, self.first_slots, strict=True):
            design = block.weights.transpose(0, 2, 1) @ f[block.features]
            np.add.at(self.first_rhs, block.parameters, (design @ y[block.outputs, :, None])[..., 0])
            np.add.at(self.first_gram, slots, design @ design.transpose(0, 2, 1))
        if self.structure is None:
            return

        # (32) Each row keeps just its J_i Gramian and data vector.
        f2 = _svec_products(f, self.structure.inputs)
        y2 = _svec_products(y, self.structure.outputs)
        for block, gram, rhs in zip(self.structure.blocks, self.second_blocks,
                                    self.second_rhs_blocks, strict=True):
            local = f2[block.features]
            gram += local @ local.transpose(0, 2, 1)
            rhs += (local @ y2[block.outputs, :, None])[..., 0]

    def quadratics(self):
        """Pull each regularized operator row back to the solver's raw moment variables."""
        # Expand the small first quadratic only at the Cholesky solver boundary.
        first = np.zeros((self.net.moment_count, self.net.moment_count))
        first.flat[self.first_indices] = self.first_gram
        structure = self.structure
        if structure is None:
            return first, self.first_rhs, None, None
        gram_start = rhs_start = 0
        for block, gram, rhs in zip(structure.blocks, self.second_blocks,
                                    self.second_rhs_blocks, strict=True):
            # nu_i = M_i svec(E[theta theta^T]) on the local coefficient pairs.
            # The lambda I in gram already gives lambda ||nu_i||^2.
            transpose = block.weights.transpose(0, 2, 1)
            n, p = block.parameters.shape
            gram_stop, rhs_stop = gram_start + n * p * p, rhs_start + n * p
            values = self._gram_entries[gram_start:gram_stop].reshape(n, p, p)
            vectors = self._rhs_entries[rhs_start:rhs_stop].reshape(n, p, 1)
            np.matmul(transpose @ gram, block.weights, out=values)
            np.matmul(transpose, rhs[..., None], out=vectors)
            gram_start, rhs_start = gram_stop, rhs_stop
        gram = structure.scatter_gram(self._gram_entries)
        rhs = np.bincount(structure.parameter_rows, self._rhs_entries, minlength=gram.shape[0])
        return first, self.first_rhs, gram, rhs


class ConservingMeanSolver:
    """Minimize x'Gx/2 - h'x with nonnegative entries and disjoint unit sums.

    The caller includes the ridge in G and converts weighted sums to unit
    sums. ADMM splits the quadratic in x from the constraints on z, with x=z.
    The positive diagonal penalty metric M is constant on each simplex, so
    the z step is an ordinary Euclidean projection on each group. Multipliers
    are stored in the original solver coordinates as rho M u between fits.
    """

    absolute_tolerance = 1.e-10
    relative_tolerance = 1.e-9
    max_iterations = 30000
    min_rho, max_rho = 1.e-6, 1.e3

    def __init__(self, groups, width):
        self.width = width
        groups = tuple(np.asarray(g, dtype=np.intp) for g in groups)
        largest = max(map(len, groups), default=0)
        self.slots = np.full((len(groups), largest), width, dtype=np.intp)
        initial = np.zeros(width)
        for row, group in enumerate(groups):
            if (group.ndim != 1 or not group.size or np.any(group < 0)
                    or np.any(group >= width) or np.unique(group).size != group.size
                    or np.any(initial[group])):
                raise ValueError("Expected nonempty, disjoint conservation groups.")
            self.slots[row, :len(group)] = group
            initial[group] = 1. / len(group)
        self.valid = self.slots < width
        self.indices = self.slots[self.valid]
        self.ranks = np.arange(1, largest + 1, dtype=float)
        self.state = initial
        self.dual = np.zeros(width)
        self.rho = 0.05
        self.iterations = 0
        self.residuals = (np.inf, np.inf)

    def _project(self, values):
        # Entries outside the internal columns (including all source means)
        # have only a lower bound. Padded slots never receive any mass.
        z = np.maximum(values, 0.)
        if self.indices.size:
            rows = np.append(values, -np.inf)[self.slots]
            rows -= rows.max(axis=1, keepdims=True)
            ordered = np.sort(rows, axis=1)[:, ::-1]
            offsets = ((ordered.cumsum(axis=1) - 1.) / self.ranks).max(axis=1)
            z[self.indices] = np.maximum(rows - offsets[:, None], 0.)[self.valid]
        return z

    def restore(self, state, dual, rho):
        """Resume the consensus variable, unscaled multiplier and penalty."""
        if (state.shape != (self.width,) or dual.shape != state.shape
                or not np.isfinite(state).all() or not np.isfinite(dual).all()
                or np.any(state < 0.) or not self.min_rho <= rho <= self.max_rho
                or not np.allclose(self._project(state), state, rtol=0., atol=2.e-10)):
            raise ValueError("Invalid first-moment ADMM checkpoint.")
        self.state, self.dual, self.rho = state.copy(), dual.copy(), rho

    def solve(self, gram, rhs, *, least_squares=None):
        """Run ADMM, returning the feasible z only after both residuals converge.

        For a QR-compressed Xing regression, least_squares supplies an
        equivalent ridge-augmented (D, y). Its SVD evaluates the same ADMM
        quadratic update without solving the normal equations.
        """
        if (gram.shape != (self.width, self.width) or rhs.shape != (self.width,)
                or not np.isfinite(gram).all() or not np.isfinite(rhs).all()):
            raise ValueError("Invalid first-moment quadratic.")
        metric = gram.diagonal().copy()
        if np.any(metric <= 0.):
            raise ValueError("The regularized Gram diagonal must be positive.")
        if self.indices.size:
            maxima = np.append(metric, 0.)[self.slots].max(axis=1)
            metric[self.indices] = np.broadcast_to(maxima[:, None], self.slots.shape)[self.valid]
        # y = sqrt(M) x equilibrates state and demand features. The scale
        # changes with the accumulated data, so reconstruct u on every call.
        scale = np.sqrt(metric)
        z, rho = self.state, self.rho
        u = self.dual / (rho * metric)
        if least_squares is None:
            system = gram / scale[:, None] / scale
            linear = rhs / scale
            factor = None
        else:
            design, response = least_squares
            if (response.ndim != 1 or design.shape != (len(response), self.width)
                    or len(response) < self.width):
                raise ValueError("Expected a tall ridge-augmented regression.")
            left, sigma, vt = svd(design / scale, full_matrices=False)
            score = sigma * (left.T @ response)
            eigenvalues = sigma**2

        for iteration in range(1, self.max_iterations + 1):
            # (G + rho M) x = h + rho M (z - u). Reuse the factorization
            # within this fit, including across penalty changes for the SVD.
            shift = rho * scale * (z - u)
            if least_squares is None:
                if factor is None:
                    shifted = system.copy()
                    shifted.flat[::self.width + 1] += rho
                    factor = cho_factor(shifted, lower=True, check_finite=False)
                x = cho_solve(factor, linear + shift, check_finite=False) / scale
            else:
                x = (vt.T @ ((score + vt @ shift) / (eigenvalues + rho))) / scale
            previous = z
            z = self._project(x + u)
            u += x - z

            # Test consensus in coefficient units and dual stationarity in
            # the inverse diagonal metric, M^{-1} s = rho (z - z_old).
            primal = np.max(np.abs(x - z))
            movement = np.max(np.abs(z - previous))
            dual = rho * movement
            if not np.isfinite(primal + dual):
                raise ArithmeticError("Nonfinite first-moment ADMM residual.")
            size = max(np.max(np.abs(x)), np.max(np.abs(z)))
            eps_p = self.absolute_tolerance + self.relative_tolerance * size
            eps_d = self.absolute_tolerance + self.relative_tolerance * rho * np.max(np.abs(u))
            # A small penalty alone must not hide a moving consensus iterate.
            primal_ratio = primal / eps_p
            dual_ratio = max(dual / eps_d, movement / eps_p)
            if max(primal_ratio, dual_ratio) <= 1.:
                self.state, self.dual, self.rho = z.copy(), (rho * metric) * u, rho
                self.iterations, self.residuals = iteration, (primal, dual)
                return z

            if iteration % 20 == 0:
                # Balance normalized residuals without changing the multiplier.
                new_rho = rho
                if primal_ratio > 5. * dual_ratio:
                    new_rho = min(self.max_rho, 2. * rho)
                elif dual_ratio > 5. * primal_ratio:
                    new_rho = max(self.min_rho, 0.5 * rho)
                if new_rho != rho:
                    u *= rho / new_rho
                    rho, factor = new_rho, None

        raise ArithmeticError(
            f"First-moment ADMM failed after {iteration} iterations "
            f"(primal={primal:.3g}, dual={dual:.3g}, movement={movement:.3g}, rho={rho:.3g})."
        )


class FlowConservation:
    """The subspace of lifted moments for columns without exterior outflow."""

    def __init__(self, constraints, units):
        # In scaled coordinates theta = D v the lift must be supported on
        # ker([-1, C D]). Each column of A belongs to at most one row of C.
        self.constraints = csr_matrix(constraints)
        self.groups = tuple(np.flatnonzero(row) for row in constraints)
        self.weights = tuple(row[group] * units[group]
                             for group, row in zip(self.groups, constraints, strict=True))

        width = len(units)
        conserved = np.concatenate(self.groups) if self.groups else np.empty(0, dtype=np.intp)
        free = np.setdiff1d(np.arange(width), conserved)
        basis = np.zeros((width + 1, width + 1 - len(self.groups)))
        # The first direction has unit mass in every conserved column before
        # normalization. Each column's remaining directions have zero mass.
        basis[0, 0] = 1.
        basis[free + 1, np.arange(1, len(free) + 1)] = 1.
        offset = 1 + len(free)
        for group, scale in zip(self.groups, self.weights, strict=True):
            basis[group + 1, 0] = scale / (scale @ scale)
            tangent = null_space(scale[None, :])
            basis[group + 1, offset:offset + tangent.shape[1]] = tangent
            offset += tangent.shape[1]
        basis[:, 0] /= np.linalg.norm(basis[:, 0])
        if width <= 32:
            self.basis, self.transpose = basis, basis.T
        else:
            self.basis = csr_matrix(basis)
            self.transpose = self.basis.T.tocsr()

    def correct_mean(self, scaled):
        """Round the mean into the nonnegative set while keeping unit column sums."""
        mean = np.maximum(scaled, 0.)
        for group, group_units in zip(self.groups, self.weights, strict=True):
            mass = group_units @ mean[group]
            mean[group] = mean[group] / mass if mass > 0. else 1. / (len(group) * group_units)
        return mean

    def residual(self, mean, raw):
        """Check both affine moment identities on the corrected physical fit."""
        first = self.constraints @ mean - 1.
        second = self.constraints @ raw - mean[None, :]
        return max(np.max(np.abs(first), initial=0.), np.max(np.abs(second), initial=0.))

    def project(self, matrix):
        """Project a symmetric lift onto the PSD cone restricted to the subspace."""
        reduced = self.transpose @ (self.transpose @ matrix).T
        values, vectors = eigh(reduced, check_finite=False, driver="evd")
        positive = values > 0.
        root = self.basis @ (vectors[:, positive] * np.sqrt(values[positive]))
        return root @ root.T


def first_moment_fit(gram, data):
    """Initialize the joint solver with a nonnegative fit before enforcing conservation."""
    factor = np.linalg.cholesky(gram)
    target = solve_triangular(factor, data, lower=True, check_finite=False)
    unconstrained = solve_triangular(factor.T, target, check_finite=False)
    if np.all(unconstrained >= 0):
        return unconstrained
    return nnls(factor.T, target)[0]


class JointMomentSolver:
    """Solve the joint ridge problem with a single PSD lift and nonnegative means.

    The statistics use physical coefficients. A diagonal change of units
    conditions the numerical problem without changing its loss or feasible set.
    ADMM splits the quadratic loss from the two cone constraints and warm
    starts at the previous fit.
    """

    def __init__(self, units, *, absolute_tolerance=2.e-6, relative_tolerance=1.e-4,
                 max_iterations=1000, conservation=None, diagonal_first=False):
        self.units = np.asarray(units, dtype=float)
        self.width = len(self.units)
        # Both packings are orthonormal for the Frobenius inner product.
        # Keep packing independent of the numerical factorization backend.
        self.left, self.right, self.weights = symmetric_pairs(
            self.width, diagonal_first=diagonal_first)
        self.raw_units = self.units[self.left] * self.units[self.right]
        self.absolute_tolerance = absolute_tolerance
        self.relative_tolerance = relative_tolerance
        self.max_iterations = max_iterations
        self.conservation = conservation
        self.state = None
        self.rho = None
        self.iterations = 0
        self.residuals = None
        self.conservation_residual = None
        self._sparse_pattern = None

    def pack(self, matrix):
        return matrix[self.left, self.right] * self.weights

    def set_lift(self, matrix, theta, raw):
        matrix[0, 0] = 1.
        matrix[0, 1:] = matrix[1:, 0] = theta
        square = matrix[1:, 1:]
        values = raw / self.weights
        square[self.left, self.right] = square[self.right, self.left] = values

    def factors(self, first_gram, second_gram, rho):
        mean = first_gram.copy()
        mean.flat[::self.width + 1] += 3. * rho
        first_factor = cho_factor(mean, check_finite=False)
        # The mean occurs twice in the lift and once in the nonnegative
        # copy. The raw moment occurs only in the symmetric block.
        if issparse(second_gram):
            second_factor = splu(second_gram + rho * eye(second_gram.shape[0], format="csc"))
            return first_factor, second_factor.solve
        shifted = second_gram.copy()
        shifted.flat[::len(self.left) + 1] += rho
        second_factor = cho_factor(shifted, check_finite=False)
        return first_factor, lambda b: cho_solve(second_factor, b, check_finite=False)

    def _scale_sparse(self, matrix, scale):
        """Cache unit products only while the sparse structure stays unchanged."""
        matrix = matrix.tocsc(copy=False)
        old = self._sparse_pattern
        if (old is None or not np.array_equal(old[0], matrix.indptr)
                or not np.array_equal(old[1], matrix.indices)):
            rows = self.raw_units[matrix.indices]
            columns = np.repeat(self.raw_units, np.diff(matrix.indptr))
            self._sparse_pattern = matrix.indptr.copy(), matrix.indices.copy(), rows * columns
        data = matrix.data * (self._sparse_pattern[2] / scale)
        return csc_matrix((data, matrix.indices, matrix.indptr), shape=matrix.shape)

    def solve(self, first_gram, first_rhs, second_gram, second_rhs, *, samples):
        scale = max(samples, 1)
        first_gram = first_gram * self.units[:, None] * self.units / scale
        first_rhs = first_rhs * self.units / scale
        if issparse(second_gram):
            second_gram = self._scale_sparse(second_gram, scale)
        else:
            second_gram = second_gram * self.raw_units[:, None] * self.raw_units / scale
        second_rhs = second_rhs * self.raw_units / scale
        entries = second_gram.data if issparse(second_gram) else second_gram
        if not all(np.isfinite(v).all() for v in (first_gram, first_rhs, entries, second_rhs)):
            raise ArithmeticError("Nonfinite joint moment quadratic.")

        lift = np.empty((self.width + 1, self.width + 1))
        if self.state is None:
            mean = first_moment_fit(first_gram, first_rhs)
            if self.conservation is not None:
                mean = self.conservation.correct_mean(mean)
            self.set_lift(lift, mean, self.pack(np.outer(mean, mean)))
            projected, nonnegative = lift.copy(), mean.copy()
            dual_lift, dual_mean = np.zeros_like(lift), np.zeros_like(mean)
            positive_diagonal = second_gram.diagonal()
            positive_diagonal = positive_diagonal[positive_diagonal > 0.]
            if not positive_diagonal.size:
                raise ArithmeticError("The joint problem has no observable second-moment terms.")
            rho = max(np.median(positive_diagonal), 1.e-6)
        else:
            projected, nonnegative, dual_lift, dual_mean = self.state
            rho = self.rho
        first_factor, solve_second = self.factors(first_gram, second_gram, rho)
        factor_primal = self.absolute_tolerance * np.sqrt(lift.size + self.width)
        factor_dual = self.absolute_tolerance * np.sqrt(len(self.left) + self.width)
        relaxation = 1.6

        for iteration in range(1, self.max_iterations + 1):
            mean = cho_solve(first_factor, first_rhs + rho * (
                2. * (projected[0, 1:] - dual_lift[0, 1:]) + nonnegative - dual_mean),
                check_finite=False,
            )
            raw = solve_second(second_rhs + rho * (
                self.pack(projected[1:, 1:]) - self.pack(dual_lift[1:, 1:])))
            self.set_lift(lift, mean, raw)

            relaxed_lift = relaxation * lift + (1. - relaxation) * projected
            relaxed_mean = relaxation * mean + (1. - relaxation) * nonnegative
            if self.conservation is None:
                values, vectors = eigh(relaxed_lift + dual_lift, check_finite=False, driver="evd")
                updated = (vectors * np.maximum(values, 0.)) @ vectors.T
            else:
                updated = self.conservation.project(relaxed_lift + dual_lift)
            updated_mean = np.maximum(relaxed_mean + dual_mean, 0.)
            dual_lift = dual_lift + relaxed_lift - updated
            dual_mean = dual_mean + relaxed_mean - updated_mean
            dual_step = updated - projected
            primal = np.hypot(np.linalg.norm(lift - updated), np.linalg.norm(mean - updated_mean))
            dual = rho * np.hypot(
                np.linalg.norm(2. * dual_step[0, 1:] + updated_mean - nonnegative),
                np.linalg.norm(dual_step[1:, 1:]),
            )
            primal_limit = factor_primal + self.relative_tolerance * max(
                np.hypot(np.linalg.norm(lift), np.linalg.norm(mean)),
                np.hypot(np.linalg.norm(updated), np.linalg.norm(updated_mean)),
            )
            dual_limit = factor_dual + self.relative_tolerance * rho * np.hypot(
                np.linalg.norm(2. * dual_lift[0, 1:] + dual_mean),
                np.linalg.norm(dual_lift[1:, 1:]),
            )
            if not np.isfinite(primal + dual + primal_limit + dual_limit):
                raise ArithmeticError("Nonfinite joint moment ADMM residual.")
            projected, nonnegative = updated, updated_mean
            if primal <= primal_limit and dual <= dual_limit:
                break
            if iteration % 25 == 0:
                # Balance scaled residuals and refactor only for large changes.
                ratio = (primal / primal_limit) / max(dual / dual_limit, 1.e-12)
                update = 2. if ratio > 5. else .5 if ratio < .2 else 1.
                if update != 1.:
                    rho *= update
                    dual_lift /= update
                    dual_mean /= update
                    first_factor, solve_second = self.factors(first_gram, second_gram, rho)
        else:
            raise ArithmeticError(
                f"Global moment fit did not converge after {iteration} iterations. "
                f"Primal residual {primal:.3g} (limit {primal_limit:.3g}), "
                f"dual residual {dual:.3g} (limit {dual_limit:.3g})."
            )

        if not np.isfinite(projected).all() or projected[0, 0] <= 0.:
            raise ArithmeticError("Invalid normalized lift after joint ADMM.")
        warm_state = projected, nonnegative, dual_lift, dual_mean

        # Read a feasible point from the PSD copy. A shift in the mean keeps
        # its Schur complement unchanged when rounding small negatives to zero.
        projected = projected / projected[0, 0]
        projected_mean = projected[0, 1:]
        if self.conservation is None:
            theta = np.maximum(projected_mean, 0.)
        else:
            # The old Schur complement has zero covariance in each conserved
            # sum. The corrected mean preserves both affine moment identities.
            theta = self.conservation.correct_mean(projected_mean)
        raw = projected[1:, 1:] - np.outer(projected_mean, projected_mean) + np.outer(theta, theta)
        theta = theta * self.units
        raw = raw * self.units[:, None] * self.units
        if not np.isfinite(theta).all() or np.any(theta < 0.) or not np.isfinite(raw).all():
            raise ArithmeticError("Invalid physical moments after the ADMM correction.")
        residual = 0.
        if self.conservation is not None:
            residual = self.conservation.residual(theta, raw)
            if not np.isfinite(residual) or residual > 2.e-9 + 1.e-12 * np.max(theta):
                raise ArithmeticError("Corrected joint moments violate flow conservation.")

        self.state = warm_state
        self.rho = rho
        self.iterations = iteration
        self.residuals = primal, dual, primal_limit, dual_limit
        self.conservation_residual = residual
        return theta, raw
