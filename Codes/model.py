"""Shared network configuration, disturbances, and simulation."""

from fractions import Fraction
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, null_space
from scipy.sparse import csr_matrix

from experiment_settings import dense_mode, read_settings
from moment_coordinates import GlobalMomentFit, symmetric_basis


def network_root(entry):
    """Accept a network directory, network/model.json or a network entry point."""
    path = Path(entry).resolve()
    folder = path if path.is_dir() else path.parent
    for candidate in (folder, folder.parent):
        if (candidate / "network" / "model.json").is_file():
            return candidate
    raise FileNotFoundError(f"No network/model.json for {entry}")


def network_for(entry):
    """Construct a new configuration, so edited files are never masked by a path cache."""
    root = network_root(entry)
    return NetworkConfig(root / "network" / "model.json", mode=read_settings(root).get("mode"))


def _indices(values, size, name):
    if not isinstance(values, list) or any(type(i) is not int or not 1 <= i <= size for i in values):
        raise ValueError(f"{name} must use one-based indices in 1..{size}.")
    return tuple(i - 1 for i in values)


class NetworkConfig:
    """Convert one-based paper indices to array indices only at the file boundary."""

    def __init__(self, model_file, *, mode=None):
        path = Path(model_file)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.model_digest = sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                                                separators=(",", ":")).encode()).hexdigest()
        graph = data["G"]
        self.links = [tuple(edge) for edge in graph["E"]]
        if not self.links or any(len(edge) != 2 for edge in self.links):
            raise ValueError("G.E must list directed links [tail, head].")
        self.n = len(self.links)
        self.vertices = tuple(graph.get("V", dict.fromkeys(v for e in self.links for v in e)))
        self.sources = tuple(data["V_src"])
        self.exits = tuple(data["V_out"])
        if not self.sources or any(len(set(seq)) != len(seq)
                                   for seq in (self.vertices, self.sources, self.exits)):
            raise ValueError("List each vertex once per vertex set and provide at least one source.")
        entries = data.get("E_ent", [[j+1 for j, (u, _) in enumerate(self.links) if u == src]
                                     for src in self.sources])
        self.entries = tuple(_indices(group, self.n, "E_ent") for group in entries)
        self.sizes = tuple(map(len, self.entries))
        if len(self.sizes) != len(self.sources) or min(self.sizes) < 2:
            raise ValueError("Each controlled source must have at least two entry links.")
        self.source = np.repeat(np.arange(len(self.sources)), self.sizes)
        self.entry_rows = np.array(sum(self.entries, ()), dtype=int)
        if len(set(self.entry_rows)) != len(self.entry_rows):
            raise ValueError("Each entry link must be assigned at most once.")
        self.entry = np.eye(self.n)[:, self.entry_rows]
        self.pairs = tuple((i, j) for j, (_, head) in enumerate(self.links)
                           for i, (tail, _) in enumerate(self.links) if i == j or head == tail)
        if "P" in data and tuple(_indices(pair, self.n, "P") for pair in data["P"]) != self.pairs:
            raise ValueError("P must list all admissible (i,j) pairs in column order.")
        self.a = np.asarray(data["A^star"], dtype=float)
        self.b = np.asarray(data["b^star"], dtype=float)
        if self.b.shape != (len(self.sources),):
            raise ValueError("b^star must contain one value per source.")
        self.B = np.asarray(data.get("B^star", self.entry * self.b[self.source]), dtype=float)
        assumptions = data.get("disturbance_assumptions", {"iid_over_time": True,
                                                          "delta_A_independent_of_delta_B": True})
        if (assumptions["iid_over_time"] is not True
                or assumptions["delta_A_independent_of_delta_B"] is not True):
            raise ValueError("The model requires i.i.d. draws over time and independent delta_A and delta_B.")
        self.delta_a = data["delta_A"]
        self.probabilities = np.asarray(self.delta_a["probabilities"], dtype=float)
        law = data["delta_B"]
        self.input_distribution = law["distribution"]
        if (self.input_distribution not in ("uniform", "linear_transform_of_uniform")
                or law["independent_uniform_draws"] is not True):
            raise ValueError("delta_B requires independent underlying uniform draws.")
        self.lower = np.asarray(law["lower"], dtype=float)
        self.upper = np.asarray(law["upper"], dtype=float)
        if (self.upper.ndim != 1 or not self.upper.size or not np.array_equal(self.lower, -self.upper)
                or not np.isfinite(self.upper).all() or np.any(self.upper < 0.)):
            raise ValueError("Uniform bounds must be finite and centered.")
        self.half_width = (self.upper - self.lower) / 2
        self.mix = np.asarray(law.get("L", np.eye(len(self.sources))) if self.input_distribution == "uniform"
                              else law["L"], dtype=float)
        if self.mix.shape != (len(self.sources), len(self.upper)) or not np.isfinite(self.mix).all():
            raise ValueError("L must map the uniform draws to one perturbation per source.")
        if self.input_distribution == "uniform" and not np.array_equal(self.mix, np.eye(len(self.sources))):
            raise ValueError("Direct uniform source perturbations require L = I.")
        # Use the decimal coefficients for the exact covariance of L z.
        loading = [[Fraction(str(c)) * Fraction(str(h)) for c, h in zip(row, self.half_width)]
                   for row in self.mix]
        self.cov_b = np.array([[float(sum(x*y for x, y in zip(u, v)) / 3) for v in loading]
                               for u in loading])
        self.units = np.asarray(data.get("Y_A", np.ones(self.n)), dtype=float)
        if self.units.shape != (self.n,):
            raise ValueError("Y_A requires one positive weight per state link.")
        columns = [j + 1 for j, (_, head) in enumerate(self.links) if head not in self.exits]
        self.columns = np.asarray(_indices(data.get("S_A", columns), self.n, "S_A"), dtype=int)
        self.totals = np.asarray(data.get("Z_A", self.units[self.columns]), dtype=float)
        diagonals = [np.asarray(data[k], dtype=float) for k in ("Q", "R", "P_f")]
        if any(v.ndim != 1 or np.any(v < 0) for v in diagonals):
            raise ValueError("Q, R and P_f must be nonnegative diagonal vectors.")
        self.q, self.r, self.p_f = map(np.diag, diagonals)
        self.horizon = data["N_h"]
        self.block_length = data["N_blklen"]
        self.ridge = data["lambda"]
        if (any(type(v) is not int or v < 1 for v in (self.horizon, self.block_length))
                or type(self.ridge) not in (int, float) or self.ridge <= 0):
            raise ValueError("N_h and N_blklen must be positive integers and lambda must be positive.")
        self.validate()
        self.scalar_noise = self.delta_a["distribution"] == "discrete"
        self.small_problem = dense_mode(self.moment_count)
        self.use_dense = dense_mode(self.moment_count, mode)
        # The compact oracle recursion uses a scalar shock and explicit fourth-order
        # maps. All other cases use physical simplex controls, including large binary graphs.
        self.box_inputs = (self.scalar_noise and all(m == 2 for m in self.sizes)
                           and self.small_problem)
        self.plan_width = len(self.sources) if self.box_inputs else len(self.source)
        self._state_law()

    def validate(self):
        vertices = set(self.vertices)
        if (vertices != {v for edge in self.links for v in edge}
                or not set(self.sources + self.exits) <= vertices):
            raise ValueError("Graph vertices are inconsistent with the edges or boundary sets.")
        if len(self.entries) != len(self.sources) or any(
                len(group) < 2 or any(self.links[i][0] != s for i in group)
                for group, s in zip(self.entries, self.sources)):
            raise ValueError("Entry links must be ordered by source.")
        if not all(np.isfinite(v).all() for v in (self.a, self.b, self.B, self.q, self.r,
                                                   self.p_f, self.units, self.totals, self.ridge)):
            raise ValueError("Network coefficients, weights and ridge must be finite.")
        n, m, s = self.n, len(self.source), len(self.sources)
        if (self.a.shape != (n, n) or self.b.shape != (s,) or self.B.shape != (n, m)
                or self.q.shape != (n, n) or self.r.shape != (m, m) or self.p_f.shape != (n, n)):
            raise ValueError("Inconsistent network, disturbance or cost dimensions.")
        if not np.array_equal(self.B, self.entry * self.b[self.source]):
            raise ValueError("B^star must agree with b^star and E_ent in source order.")
        if np.any(self.b < np.abs(self.mix) @ self.half_width):
            raise ValueError("The disturbance support permits negative source inputs.")
        expected = [j for j, (_, head) in enumerate(self.links) if head not in self.exits]
        if (not np.array_equal(self.columns, expected) or not np.all(self.units > 0)
                or not np.array_equal(self.totals, self.units[self.columns])):
            raise ValueError("Inconsistent Y_A, S_A and Z_A for the internal columns.")
        p = self.probabilities
        if (p.shape != (len(self.delta_a["values"]),) or not np.isfinite(p).all() or np.any(p < 0)
                or not np.isclose(p.sum(), 1., atol=1e-14, rtol=0)):
            raise ValueError("delta_A needs one probability per value, summing to one.")

    def validate_matrices(self, matrices):
        """Check nonnegativity, topology, mean and conservation before sampling."""
        masks = np.zeros((self.n, self.n), dtype=bool)
        masks[tuple(np.asarray(self.pairs).T)] = True
        if not np.isfinite(matrices).all() or np.any(matrices < 0) or np.any(matrices[:, ~masks] != 0):
            raise ValueError("A realization violates positivity or the support P.")
        np.testing.assert_allclose(np.einsum("k,kij->ij", self.probabilities, matrices),
                                   self.a, rtol=0, atol=2e-15)
        sums = (self.units @ matrices)[:, self.columns]
        np.testing.assert_allclose(sums, np.broadcast_to(self.totals, sums.shape), rtol=0, atol=1e-12)

    def draw_b(self, rng, shape):
        """Draw b once per source. Entry columns share the corresponding draw."""
        z = rng.uniform(self.lower, self.upper, (*shape, len(self.upper)))
        if self.input_distribution == "uniform":
            return self.b + z
        # Sum equal loadings before scaling to preserve the paired draws.
        perturbation = np.empty((*shape, len(self.sources)))
        for s, row in enumerate(self.mix):
            nz = row != 0
            weights = row[nz]
            if weights.size and np.all(weights == weights[0]):
                perturbation[..., s] = weights[0] * z[..., nz].sum(axis=-1)
            else:
                perturbation[..., s] = z @ row
        return self.b + perturbation

    @cached_property
    def coefficient_support(self):
        """Map allowed state entries and shared source coefficients to [A, B]."""
        rows, cols = np.asarray(self.pairs).T
        count = len(self.pairs)
        return (np.r_[rows, self.entry_rows],
                np.r_[cols, self.n + np.arange(len(self.source))],
                np.r_[np.arange(count), count + self.source])

    @property
    def moment_count(self):
        """Number of supported state entries plus one coefficient per source."""
        return len(self.pairs) + len(self.sources)

    @cached_property
    def true_mean(self):
        """Physical coefficient mean in the same order as the estimator."""
        rows, cols = np.asarray(self.pairs).T
        return np.r_[self.a[rows, cols], self.b]

    @cached_property
    def true_raw_moment(self):
        """Unconditional raw second moment in the physical coefficient support."""
        rows, cols = np.asarray(self.pairs).T
        if self.scalar_noise:
            d = self.D[rows, cols]
            covariance = block_diag(self.var_xi * np.outer(d, d), self.cov_b)
            return covariance + np.outer(self.true_mean, self.true_mean)

        state_means = self.a_modes[:, rows, cols]
        demands = np.broadcast_to(self.b, (len(self.a_modes), len(self.b)))
        means = np.column_stack((state_means, demands))
        second = (means.T * self.probabilities) @ means
        # A residual is shared by a whole column, except in the nominal atom.
        loadings = (state_means - (rows == cols)) * np.sqrt(self.column_variance[cols])
        loadings[self.nominal_mode] = 0.
        second[:len(rows), :len(rows)] += ((loadings.T * self.probabilities) @ loadings
                                          * (cols[:, None] == cols))
        second[len(rows):, len(rows):] += self.cov_b
        return second

    @cached_property
    def oracle_moments(self):
        """Oracle in full split coordinates, also used for assumption verification."""
        return GlobalMomentFit(self.a[None], np.ones((1, 1)), self.b[None],
                               (self.coefficient_support,), self.true_raw_moment[None])

    @cached_property
    def observable_input_basis(self):
        """Common affine direction followed by each source's simplex tangents."""
        center = 1. / np.asarray(self.sizes)[self.source]
        # A deterministic sign convention makes binary fractions map to (2w-1)/sqrt(2).
        if self.box_inputs:
            tangent = np.kron(np.eye(len(self.sources)), [[1.], [-1.]]) / np.sqrt(2.)
        else:
            tangent = block_diag(*(null_space(np.ones((1, m))) for m in self.sizes))
        return np.column_stack((center / np.linalg.norm(center), tangent))

    @cached_property
    def input_projector(self):
        """Orthogonal projection onto the observable input space."""
        if self.box_inputs:
            return self.observable_input_basis @ self.observable_input_basis.T
        center = 1. / np.asarray(self.sizes)[self.source]
        same_source = self.source[:, None] == self.source
        tangent = np.eye(len(self.source)) - same_source * center
        return tangent + np.outer(center, center) / (center @ center)

    @cached_property
    def observable_basis(self):
        """Embed the observable [state, input] coordinates into physical space."""
        return block_diag(np.eye(self.n), self.observable_input_basis)

    @cached_property
    def observable_mean_weight(self):
        """Metric giving each structured source coefficient unit squared norm."""
        inputs = self.observable_input_basis
        if len(set(self.sizes)) == 1:
            # Projector trace = 1 + sum(m_s - 1), shared equally among equal-size blocks.
            return np.r_[np.ones(self.n), np.full(inputs.shape[1], len(self.sizes) / inputs.shape[1])]
        projector = inputs @ inputs.T
        groups = [self.source == s for s in range(len(self.sources))]
        gram = np.array([[np.linalg.norm(projector[np.ix_(s, r)])**2
                          for r in groups] for s in groups])
        weights = np.linalg.solve(gram, np.ones(len(groups)))
        observable = inputs.T @ (weights[self.source, None] * inputs)
        np.testing.assert_allclose(observable, np.diag(observable.diagonal()), atol=1.e-14)
        return np.r_[np.ones(self.n), observable.diagonal()]

    @cached_property
    def reduced_basis(self):
        """Images of supported coefficients in the two-outlet regression."""
        if not self.box_inputs:
            raise ValueError("Full-split regressions use the sparse coefficient support.")
        basis = np.zeros((self.moment_count, self.n, self.observable_basis.shape[1]))
        for k, (i, j) in enumerate(self.pairs):
            basis[k, i, j] = 1.
        for s in range(len(self.sources)):
            use = self.source == s
            basis[len(self.pairs) + s, :, self.n:] = self.entry[:, use] @ self.observable_input_basis[use]
        return basis

    def _state_law(self):
        """Prepare the ordered support of the state matrix and validate its mean."""
        law = self.delta_a
        if self.scalar_noise:
            if self.box_inputs:
                self.base = self.entry[:, 1::2]
                self.direction = self.entry[:, ::2] - self.base
            self.D = np.asarray(law["D"], dtype=float)
            self.xi = np.asarray(law["values"], dtype=float)
            if (self.D.shape != self.a.shape or self.xi.shape != self.probabilities.shape
                    or not np.isfinite(self.D).all() or not np.isfinite(self.xi).all()):
                raise ValueError("D must match A^star and each scalar shock needs a probability.")
            self.var_xi = float(sum(Fraction(str(p)) * Fraction(str(x))**2
                                    for p, x in zip(self.probabilities, self.xi)))
            self.validate_matrices(self.a + self.xi[:, None, None] * self.D)
            return
        if law["distribution"] != "conditional_discrete":
            raise ValueError("Use discrete or conditional_discrete for delta_A.")
        if law["values"] != list(range(len(self.probabilities))):
            raise ValueError("Mode indices must start at zero and be consecutive.")
        # A discrete mixture without column shocks is the empty-group case.
        eta = law.setdefault("eta", {"zero_at_k": 0, "independent_given_k": True, "groups": []})
        self.nominal_mode = eta["zero_at_k"]
        if (type(self.nominal_mode) is not int or not 0 <= self.nominal_mode < len(self.probabilities)
                or eta["independent_given_k"] is not True):
            raise ValueError("Specify independent column residuals and a valid zero_at_k mode.")
        self.mode_cdf = self.probabilities.cumsum()
        self.mode_cdf[-1] = 1.
        # Each triple replaces one entry of A^star in the listed modes.
        self.a_modes = np.tile(self.a, (len(self.probabilities), 1, 1))
        for block in law["A_k"]:
            modes = block["k"] if isinstance(block["k"], list) else [block["k"]]
            if not modes or any(type(k) is not int or not 0 <= k < len(self.a_modes) for k in modes):
                raise ValueError("Invalid mode in delta_A.A_k.")
            for i, j, value in block["entries"]:
                row, col = _indices([i, j], self.n, "A_k")
                self.a_modes[modes, row, col] = value
        self.validate_matrices(self.a_modes)
        self.column_factors, self.column_thresholds, self.column_variance = self._column_law()

    def _column_law(self):
        """A(t) = A_k + (A_k - I) diag(eta), with eta zero in the nominal atom."""
        groups = self.delta_a["eta"]["groups"]
        # Reserve the final factor for zero residuals in the nominal mode.
        levels = max([1] + [len(group["values"]) for group in groups])
        factors = np.ones((self.n, levels + 1))
        thresholds = np.ones((self.n, levels - 1))
        variance = np.zeros(self.n)
        assigned = set()
        for group in groups:
            columns = np.asarray(_indices(group["J"], self.n, "J"), dtype=int)
            ids = _indices(group["J"] + group.get("J_0", []), self.n, "J or J_0")
            if len(set(ids)) != len(ids) or assigned.intersection(ids):
                raise ValueError("Conditional column groups must be disjoint.")
            assigned.update(ids)
            offsets = np.asarray(group["values"], dtype=float)
            probabilities = np.asarray(group["probabilities"], dtype=float)
            if (group["distribution"] != "discrete" or offsets.ndim != 1 or not offsets.size
                    or probabilities.shape != offsets.shape or not np.isfinite(offsets).all()
                    or not np.isfinite(probabilities).all() or np.any(probabilities < 0.)
                    or abs(probabilities.sum() - 1.) > 1.e-14
                    or abs(probabilities @ offsets) > 1.e-14 or np.any(offsets < -1.)):
                raise ValueError("Expected a centered finite discrete column law.")
            thresholds[list(ids), :len(offsets)-1] = probabilities.cumsum()[:-1]
            factors[columns, :len(offsets)] = 1. + offsets
            variance[columns] = np.sum(probabilities * offsets**2)
        diagonal = np.diagonal(self.a_modes, axis1=1, axis2=2)
        if np.any((1. - diagonal) * factors.max(axis=1) > 1. + 1.e-13):
            raise ValueError("A state perturbation produces a negative diagonal.")
        return factors, thresholds, variance

    def draw_disturbances(self, runs, steps, seed):
        """Keep the original random streams and draw order for each disturbance law."""
        if self.delta_a["distribution"] == "discrete":
            rng = np.random.Generator(np.random.PCG64(seed))
            xi = rng.choice(self.xi, size=(runs, steps), p=self.probabilities)
            return xi, self.draw_b(rng, (runs, steps))
        if not isinstance(seed, np.random.SeedSequence):
            seed = np.random.SeedSequence(seed)
        mode_seed, column_seed, demand_seed = seed.spawn(3)
        uniform = np.random.default_rng(mode_seed).random((runs, steps))
        modes = self.mode_cdf.searchsorted(uniform, side="right").astype(np.intp)
        draws = np.random.default_rng(column_seed).random((runs, steps, self.n))
        dtype = np.min_scalar_type(self.column_factors.shape[1] - 1)
        indices = (draws[..., None] >= self.column_thresholds).sum(axis=-1, dtype=dtype)
        indices[modes == self.nominal_mode] = self.column_factors.shape[1] - 1
        demands = self.draw_b(np.random.default_rng(demand_seed), (runs, steps))
        return modes, indices, demands


class NetworkSimulation:
    """Run one network on paired training, open-loop or test paths."""

    def __init__(self, config):
        self.config = config
        self.entry = config.entry
        self.entry_rows = config.entry_rows
        self.q = config.q.diagonal().copy()
        self.r = config.r.diagonal().copy()
        if not config.scalar_noise:
            self.increments = tuple(csr_matrix(matrix - np.eye(config.n)) for matrix in config.a_modes)

    @cached_property
    def oracle_fit(self):
        from stochastic_mpc import build_oracle_data
        return build_oracle_data(self.config)

    def draws(self, seed, steps):
        """Return the disturbance arrays for a single path in time order."""
        return tuple(field[0] for field in self.config.draw_disturbances(1, steps, seed))

    def transition_matrices(self, shocks):
        """Return A + xi D for a single shock or a sequence of shocks."""
        return self.config.a + np.asarray(shocks)[..., None, None] * self.config.D

    def paired_successors(self, states, splits, matrices, demands):
        """Apply precomputed transition matrices in the original paired training order."""
        if states.ndim == 1:
            return matrices @ states + (self.config.base + self.config.direction * splits) @ demands
        inflows = self.config.base + self.config.direction * splits[:, None, :]
        if matrices.ndim == 2:
            # Mean-only and joint policies share the same state and input perturbations.
            return states @ matrices.T + inflows @ demands
        # Replay one recorded transition per row in the identification check.
        return (matrices @ states[..., None] + inflows @ demands[..., None])[..., 0]

    def successors(self, states, splits, *draws):
        """Advance one or several paths using the draws at the current step."""
        config = self.config
        if config.scalar_noise:
            shocks, demands = draws
            xi = shocks if np.ndim(shocks) == 0 else shocks[:, None]
            result = states @ config.a.T + xi * (states @ config.D.T)
            if config.box_inputs:
                return result + demands @ config.base.T + (demands * splits) @ config.direction.T
            result[..., self.entry_rows] += splits * demands[..., config.source]
            return result

        modes, column_indices, demands = draws
        scaled_states = states * config.column_factors[np.arange(config.n), column_indices]
        result = states.copy()
        if np.ndim(modes) == 0:
            result += (self.increments[modes] @ scaled_states.T).T
        else:
            for mode, matrix in enumerate(self.increments):
                rows = modes == mode
                result[rows] += (matrix @ scaled_states[rows].T).T
        result[..., self.entry_rows] += splits * demands[..., config.source]
        return result

    def stage_cost(self, states, splits):
        """Evaluate costs in the full split coordinates with the original summation order."""
        if not self.config.box_inputs:
            return (states**2 * self.q).sum(axis=-1) + (splits**2 * self.r).sum(axis=-1)
        Q, R = self.config.q, self.config.r
        cost = states @ Q @ states if states.ndim == 1 else np.sum((states @ Q) * states, axis=1)
        if R.any():
            flows = np.stack((splits, 1. - splits), axis=-1).reshape(*states.shape[:-1], -1)
            cost = cost + np.sum((flows @ R) * flows, axis=-1)
        return cost

    def open_loop(self, initial, splits, draws):
        """Return the initial state and one successor per prescribed split."""
        states = np.empty((len(splits) + 1, len(initial)))
        states[0] = initial
        for t, split in enumerate(splits):
            states[t + 1] = self.successors(states[t], split, *(field[t] for field in draws))
        return states

    def rollout(self, controller, bank, *, checkpoints=None):
        """Evaluate paired test paths. All disturbance arrays start with (path, time)."""
        initial, *draws = bank
        states = initial.copy()
        totals = np.zeros(len(states))
        steps = draws[0].shape[1]
        if checkpoints is not None:
            steps = int(checkpoints[-1])
            saved = np.empty((len(states), len(checkpoints)))
            index = 0
        warm = None
        for t in range(steps):
            warm = controller.plans(states, initial=warm)
            splits = warm[:, 0]
            totals += self.stage_cost(states, splits)
            states = self.successors(states, splits, *(field[:, t] for field in draws))
            if checkpoints is not None and t + 1 == checkpoints[index]:
                saved[:, index] = totals
                index += 1
        if not (np.isfinite(totals).all() and (totals > 0.).all()):
            raise ArithmeticError("Expected finite, positive, closed-loop test costs.")
        return totals if checkpoints is None else saved

    def oracle_totals(self, initial, draws):
        """Replay the training oracle on a single Xing disturbance path."""
        policy = self.controller(self.oracle_fit, True, previous_mode=0)
        state, warm = initial[None].copy(), None
        stages = np.empty(len(draws[0]))
        for t in range(len(stages)):
            plan = policy.plan(state[0], initial=warm)
            action = plan[:1]
            stages[t] = self.stage_cost(state, action)[0]
            state = self.successors(state, action, *(field[t] for field in draws))
            warm = policy.shift(plan)
        return stages.cumsum()

    def controller(self, fit, joint=True, previous_mode=None):
        """Bind the shared MPC builder to this network's configuration."""
        from stochastic_mpc import build_controller
        return build_controller(self.config, fit, joint=joint, previous_mode=previous_mode)
