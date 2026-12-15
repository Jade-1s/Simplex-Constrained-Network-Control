"""Verify Assumptions 2, 3.1 and 3.2 for a network model.

For 3.2, True certifies a common quadratic contraction for the stochastic
oracle MPC. False means that the sufficient LMI was not certified.
"""
import argparse
from collections import deque
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import json
from math import ceil, gcd, lcm, prod
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag, solve_triangular
from scipy.optimize import minimize
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve

from model import NetworkConfig
from stochastic_mpc import _quadratic_pullback, condensed_full_moments


def _tangent(size):
    """The columns e_i - e_last span the same tangent space as the paper's O_s."""
    return np.vstack((np.eye(size - 1, dtype=int), -np.ones(size - 1, dtype=int)))


def _integers(matrix):
    """Clear a single common denominator without changing the reachable span."""
    rows = [[Fraction(str(x)) for x in row] for row in matrix]
    scale = lcm(*(v.denominator for row in rows for v in row))
    return np.array([[int(v * scale) for v in row] for row in rows], dtype=object)


def _reachable(A, directions, prime=None):
    # Maintain an independent basis and queue the image of every new pivot.
    # When the queue is empty the span is A-invariant, just as at horizon n.
    if prime:
        A = (A % prime).astype(np.int64)
        directions = (directions % prime).astype(np.int64)
    queue = deque(directions.T)
    basis = {}
    while queue:
        v = queue.popleft()
        for i, u in basis.items():
            if v[i]:
                v = u[i]*v - v[i]*u
                if prime:
                    v %= prime
                else:
                    v //= gcd(*v) or 1
        nz = np.flatnonzero(v)
        if len(nz):
            basis[nz[0]] = v
            if len(basis) == len(A):
                return True
            image = A @ v
            queue.append(image % prime if prime else image)
    return False


def verify_assumption_2(A_star, B_star, source_sizes):
    """Check full tangent controllability without an ill-conditioned float rank test."""
    A = _integers(A_star)
    directions = _integers(B_star) @ block_diag(*map(_tangent, source_sizes))
    # A nonzero minor modulo a prime is also nonzero over the rationals.
    # Rank loss modulo that prime is inconclusive, so retry over the integers.
    return _reachable(A, directions, 65521) or _reachable(A, directions)


def verify_assumption_3_1(A_star, *, high_precision=False):
    """Check the nominal spectral radius. For A >= 0, Av < v with v > 0 suffices."""
    if high_precision:
        A = np.asarray(A_star, dtype=float)
        if np.any(A < 0) or not np.isfinite(A).all():
            return False
        try:
            candidate = np.linalg.solve(np.eye(len(A)) - A, np.ones(len(A)))
        except np.linalg.LinAlgError:
            return False
        if not np.isfinite(candidate).all() or np.any(candidate <= 0):
            return False
        # A positive witness bounds the induced weighted infinity norm.
        # Test it using exact decimal coefficients and binary witness entries.
        v = [Fraction(float(x)) for x in candidate]
        return all(sum(Fraction(str(a))*x for a, x in zip(row, v) if a) < limit
                   for row, limit in zip(A, v))
    return bool(np.max(np.abs(np.linalg.eigvals(A_star))) < 1.)


def _oracle(net):
    """In tangent coordinates of nominal flows, the half-gradient is Kd + Fx + c."""
    fit = net.oracle_moments
    n, m = net.B.shape
    objective = condensed_full_moments(fit, net.B[None], net.q.diagonal(),
                                       net.r.diagonal(), net.horizon, 0, net.p_f)[0]
    tangent = block_diag(*map(_tangent, net.sizes))
    # Work in nominal flows for positive sources. A zero-mean source stays in
    # split coordinates and hence needs no division by its mean.
    scale = np.where(net.b > 0, net.b, 1.)[net.source]
    lift = np.kron(np.eye(net.horizon), tangent / scale[:, None])
    K = lift.T @ objective[n:, n:] @ lift
    F = lift.T @ objective[n:, :n]
    pullback = _quadratic_pullback(fit.supports[0], fit.raw_moment[0], n, m)
    return (K + K.T) / 2, F, lift[:m], pullback


def _face_count(size):
    """One zero tangent and one distinct tangent per support of size >= 2."""
    return (1 << int(size)) - int(size)


@lru_cache(maxsize=16)
def _faces(size):
    """Enumerate distinct tangent spaces in coordinates e_i - e_last."""
    # All singleton supports have the same zero tangent space. For larger
    # supports, take differences from the last index in the support.
    basis = np.eye(size)[:-1]
    faces = [np.empty((size - 1, 0))]
    for k in range(2, size + 1):
        supports = sorted(combinations(range(size), k), key=lambda s: -s[-1])
        for support in supports:
            faces.append(basis[:, support[:-1]] - basis[:, [support[-1]]])
    return tuple(faces)


def _fixed_directions(sizes, mask):
    """A free group needs no face enumeration, even with many outlets."""
    return block_diag(*(np.empty((size - 1, 0)) if index <= 0 else _faces(size)[index]
                        for size, index in zip(sizes, mask, strict=True)))


def _check_cover(sizes, masks):
    """Check disjointness and exact coverage without expanding the full horizon."""
    counts = tuple(map(_face_count, sizes))
    covered = 0
    for i, mask in enumerate(masks):
        if np.any(mask < -1) or any(i >= count for i, count in zip(mask, counts, strict=True)):
            raise ValueError("Invalid face index.")
        previous = masks[:i]
        separate = (previous >= 0) & (mask >= 0) & (previous != mask)
        if not np.all(np.any(separate, axis=1)):
            raise ValueError("The face partition overlaps.")
        covered += prod(counts[j] for j in np.flatnonzero(mask < 0))
    if covered != prod(counts):
        raise ValueError("The face partition is incomplete.")


def _restriction(K, F, group, sizes, mask, sources):
    """Map [a, z] to [a, d] after eliminating directions on fixed faces."""
    n, width = F.shape[1], len(K)
    if np.all(mask[:sources] == 0):
        # Every applied flow derivative is identically zero. Only the state
        # block matters, irrespective of the later stages of the plan.
        return np.eye(n + width, n)
    free = np.flatnonzero(mask[group] < 0)
    U = np.eye(width)[:, free]
    V = _fixed_directions(sizes, mask)
    Z = block_diag(np.eye(n), U)
    if V.shape[1]:
        # V.T @ (K @ d + F @ a) = 0 on every fixed face.
        vk = V.T @ K
        Z[n:] -= V @ np.linalg.solve(vk @ V, np.hstack((V.T @ F, vk @ U)))
    return Z


def _sym(matrix):
    return (matrix + matrix.T) / 2


def _lmi(P, weights, Z, group, gradient, step, pullback, rate):
    """Return the full or projected contraction LMI, affine in P and weights.

    For all free groups, d_g.T (F a + K d)_g = 0 by restricted stationarity.
    The same P must work on every face. The noise is shared by both paths.
    """
    import cvxpy as cp

    n = P.shape[0]
    a, d = Z[:n], Z[n:]
    applied = np.vstack((a, step @ d))
    size = applied.shape[0]
    # Vec in the same row-major order as stochastic_mpc._quadratic_pullback.
    expected = cp.reshape(pullback @ cp.vec(P, order="C"), (size, size), order="C")
    multiplier = d.T @ cp.diag(weights[group]) @ (gradient @ Z)
    return _sym(rate * (a.T @ P @ a) - applied.T @ expected @ applied + multiplier)


def _blocks(P, weights, restrictions, group, gradient, step, pullback, rate):
    """Build each LMI slack in the supplied basis, with one P for all faces."""
    n = len(P)
    lift = block_diag(np.eye(n), step)
    expected = (pullback @ P.ravel()).reshape(len(lift), len(lift))
    base = -lift.T @ expected @ lift
    base[:n, :n] += rate * P
    for Z, row in zip(restrictions, weights):
        slack = base.copy()
        slack[n:] += row[group, None] * gradient
        yield _sym(Z.T @ slack @ Z)


def _strict(matrix):
    """Require a resolved positive numerical margin, including after projection."""
    if not np.isfinite(matrix).all():
        return False
    tolerance = 1.e-8 + 1.e-11 * np.linalg.norm(matrix, np.inf)
    try:
        np.linalg.cholesky(_sym(matrix) - tolerance * np.eye(len(matrix)))
        return True
    except np.linalg.LinAlgError:
        return False


def _certified(P, weights, restrictions, args):
    return bool(_strict(P) and np.isfinite(weights).all() and np.all(weights >= 0)
                and all(_strict(M) for M in _blocks(P, weights, restrictions, *args)))


def _global_lmi(n, groups, args):
    """Solve one global LMI with a multiplier for each source and stage."""
    import cvxpy as cp

    group = args[0]
    Z = np.eye(n + len(group))
    P = cp.Variable((n, n), symmetric=True)
    weights = cp.Variable(groups, nonneg=True)
    slack = _lmi(P, weights, Z, *args)
    # Homogeneity makes a unit positive margin equivalent to strict feasibility.
    problem = cp.Problem(cp.Minimize(cp.trace(P) + cp.sum(weights)),
                         [P >> np.eye(n), slack >> np.eye(len(Z))])
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.error.SolverError as exc:
        print(f"Global LMI solver failed. Trying the partitioned search. {exc}", file=sys.stderr)
        return None
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return None
    metric, rows = _sym(P.value), np.maximum(weights.value, 0.)[None]
    if not _certified(metric, rows, [Z], args):
        return None
    return metric, np.full((1, groups), -1, dtype=int), rows


def _negative_part(matrix):
    """Return the negative eigenpairs, skipping eigendecomposition if positive."""
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(matrix)
        bad = values < 0
        return values[bad], vectors[:, bad]
    return None


def _precondition(Z, K, n):
    """Normalize free plan directions by a nonsingular congruence for the search."""
    if Z.shape[1] == n:
        return Z
    H = Z[n:, n:].T @ K @ Z[n:, n:]
    scaled = Z.copy()
    scaled[:, n:] = solve_triangular(np.linalg.cholesky(H), Z[:, n:].T, lower=True).T
    return scaled


def _solve_partition(P, weights, active, restrictions, args, maxiter):
    """Minimize squared distances to the PSD cones over P and free multipliers.

    Target I <= P <= 150 I and a positive slack on the scaled LMIs. These
    search targets fix the scale and leave room for interval verification.
    Only the original inequalities, checked separately, establish feasibility.
    """
    group, gradient, step, pullback, rate = args
    n, groups = len(P), weights.shape[1]
    identity = np.eye(n)
    lift = block_diag(identity, step)
    scale = 1.5  # Relative scale of multiplier variables in the optimizer.

    def unpack(x):
        metric = _sym(x[:n*n].reshape(n, n))
        rows = np.zeros_like(weights)
        rows[active] = x[n*n:] * scale
        return metric, rows

    def objective(x):
        metric, rows = unpack(x)
        loss = 0.
        dP = np.zeros_like(metric)
        dw = np.zeros_like(rows)
        for sign, offset in ((1., -1.), (-1., 150.)):
            part = _negative_part(sign * metric + offset * identity)
            if part is not None:
                values, U = part
                loss += values @ values
                dP += sign * (U * values) @ U.T

        # The derivative of half the squared cone distance is the negative
        # part of each slack. Lift it back before applying the common adjoint.
        R = np.zeros((lift.shape[1], lift.shape[1]))
        for i, slack in enumerate(_blocks(metric, rows, restrictions, *args)):
            slack.flat[::len(slack) + 1] -= 0.005
            part = _negative_part(slack)
            if part is None:
                continue
            values, U = part
            loss += values @ values
            V = restrictions[i] @ U
            R += (V * values) @ V.T
            terms = ((gradient @ V) * V[n:] * values).sum(axis=1)
            dw[i] = np.bincount(group, weights=terms, minlength=groups)
        dP += rate * R[:n, :n] - (pullback.T @ (lift @ R @ lift.T).ravel()).reshape(n, n)
        return 0.5 * loss, np.r_[_sym(dP).ravel(), dw[active] * scale]

    x = np.r_[P.ravel(), weights[active] / scale]
    bounds = [(None, None)] * (n*n) + [(0., None)] * int(active.sum())
    result = minimize(objective, x, method="L-BFGS-B", jac=True, bounds=bounds,
                      options=dict(maxiter=maxiter, gtol=1.e-10, ftol=1.e-15, maxcor=15))
    return unpack(result.x)


def _refine(counts, masks, weights, restrictions, P, args, limit):
    """Split poorly satisfied cases on a free group with large stationarity error."""
    group, gradient = args[:2]
    directions = []
    for Z, M in zip(restrictions, _blocks(P, weights, restrictions, *args)):
        values, vectors = np.linalg.eigh(M)
        directions.append((values[0], Z @ vectors[:, 0]))
    threshold = min(0., 0.35 * min(value for value, _ in directions))
    children, starts = [], []
    remaining = limit - len(masks)
    for mask, row, (value, v) in zip(masks, weights, directions):
        # Reserve enough space to carry each unsplit mask into the next cover.
        eligible = (mask < 0) & np.array([count - 1 <= remaining for count in counts])
        if value > threshold or not eligible.any():
            children.append(mask)
            starts.append(row)
            continue
        residual = np.bincount(group, weights=(gradient @ v) * v[len(P):],
                               minlength=len(mask))
        split = np.argmax(np.where(eligible, np.abs(residual), -1.))
        remaining -= counts[split] - 1
        # Enumerate every child, so a split cannot discard any active set.
        for index in range(counts[split]):
            child, start = mask.copy(), row.copy()
            child[split], start[split] = index, 0.
            children.append(child)
            starts.append(start)
    return np.asarray(children), np.asarray(starts)


def _oracle_lmi_data(net, rate):
    if not 0 < rate < 1:
        raise ValueError("The mean-square contraction rate must be between zero and one.")
    K, F, step, pullback = _oracle(net)
    groups = net.horizon * len(net.sizes)
    group = np.repeat(np.arange(groups), np.tile(np.asarray(net.sizes) - 1, net.horizon))
    return K, F, (group, np.hstack((F, K)), step, pullback, rate)


def _unresolved(reason):
    print(f"Assumption 3.2 is inconclusive. {reason}", file=sys.stderr)
    return None


def _partitioned_lmi(net, K, F, args):
    """Search using a complete cover, with no up-front exponential allocation."""
    group, _, _, pullback, rate = args
    n, m = net.B.shape
    sources = len(net.sizes)
    sizes = tuple(net.sizes) * net.horizon
    counts = tuple(map(_face_count, sizes))
    # Bound the two lists of float64 restrictions before generating any
    # Cartesian product. A free group represents all of its possible faces.
    bytes_per_case = 2 * np.dtype(float).itemsize * (n + len(K)) ** 2
    limit = max(1, min(2000, (512 * 1024**2) // bytes_per_case))
    if prod(counts[:sources]) <= limit:
        first = product(*(range(count) for count in counts[:sources]))
        masks = np.array([prefix + (-1,) * (len(sizes) - sources) for prefix in first],
                         dtype=int)
    else:
        masks = np.full((1, len(sizes)), -1, dtype=int)
    weights = np.ones(masks.shape)

    # Start at the stochastic Lyapunov solution rate P - E[A.T P A] = I.
    rows = np.arange(n * (n + m)).reshape(n, n + m)[:, :n].ravel()
    P = _sym(spsolve(rate * eye(n*n) - pullback[rows], np.eye(n).ravel()).reshape(n, n))
    if not np.isfinite(P).all():
        return _unresolved("The Lyapunov initialization returned a nonfinite matrix.")

    budgets = (130, 250, 250, 250)
    for index, iterations in enumerate(budgets):
        _check_cover(sizes, masks)
        full = [_restriction(K, F, group, sizes, mask, sources) for mask in masks]
        scaled = [_precondition(Z, K, n) for Z in full]
        active = (masks < 0) & np.any(masks[:, :sources] != 0, axis=1)[:, None]
        P, weights = _solve_partition(P, weights, active, scaled, args, iterations)
        if _certified(P, weights, full, args):
            return P, masks, weights
        if index == len(budgets) - 1:
            break
        refined, weights = _refine(counts, masks, weights, scaled, P, args, limit)
        if len(refined) == len(masks):
            return _unresolved(f"No admissible refinement of {len(masks)} cases "
                               f"within the {limit}-case search limit.")
        masks = refined
        del full, scaled
    return _unresolved(f"The partition search exhausted {len(budgets)} rounds without a certificate.")


def _search(net, rate, *, partition_only):
    K, F, args = _oracle_lmi_data(net, rate)
    if not _strict(K):
        return _unresolved("The tangent Hessian lacks a resolved positive margin.")
    # The dense cone solve is economical for small LMI blocks. Its dimension
    # depends on both state and horizon, independently of the input encoding.
    if not partition_only and net.n + len(K) <= 64:
        try:
            solution = _global_lmi(net.n, net.horizon * len(net.sizes), args)
        except ImportError:
            # SciPy can still search for a certificate without CVXPY.
            solution = None
        if solution is not None:
            return solution
    return _partitioned_lmi(net, K, F, args)


def solve_face_certificate(net, *, rate=0.98):
    """Seek a common P and multipliers using only the adaptive face search."""
    return _search(net, rate, partition_only=True)


def solve_certificate(net, *, rate=0.98):
    """Choose a search by LMI dimension, returning (P, masks, weights) or None."""
    return _search(net, rate, partition_only=False)


class _IntervalOracle:
    """Independently reconstruct the stochastic oracle and its LMIs in Arb.

    Only the state-noise law depends on the distribution type. Both the
    unrestricted and partitioned certificates use the same coordinates.
    Create and use this object inside a single flint.ctx.workprec context.
    """

    def __init__(self, net):
        from flint import arb, arb_mat, fmpq

        self.net = net
        self.mat = arb_mat
        self.n, self.m = net.B.shape

        @lru_cache(maxsize=8192, typed=True)
        def number(value, rounded=False):
            # Decimal model inputs and binary64 solution entries have different
            # meanings. Candidate entries are passed in as exact Fractions.
            x = value if isinstance(value, Fraction) else Fraction(str(value))
            mid = fmpq(x.numerator, x.denominator)
            if rounded and x:
                # The conditional law is exported from floating point. Enclose
                # the rational coefficients as well, including repeated cuts
                # whose tiny positive stored probability may represent zero.
                return arb(mid, fmpq(1, 10**14))
            return arb(mid)

        self.number = number
        self.identity = self.matrix(np.eye(self.n, dtype=int))
        self.A, self.modes = self.state_law()
        self.B = self.matrix(net.B)
        self.entry = net.entry_rows
        self.sources = net.source
        self.demand = [number(v) for v in net.b]
        mixing = self.matrix(net.mix)
        variance = self.diagonal([number(h)**2 / 3 for h in net.half_width])
        covariance = mixing * variance * mixing.transpose()
        self.second = [[self.demand[i]*self.demand[j] + covariance[int(i), int(j)]
                        for j in self.sources] for i in self.sources]
        # The pullbacks use physical splits. Convert to nominal flows only
        # when lifting the tangent plan and selecting its first move.
        basis = block_diag(*map(_tangent, net.sizes))
        tangent = arb_mat([[number(int(x)) / (self.demand[s] if net.b[s] > 0 else 1)
                            for x in row] for s, row in zip(self.sources, basis)])
        self.step = tangent
        self.K, self.F = self.cost_blocks()
        self.positive(self.K)

    def matrix(self, values, *, rounded=False):
        return self.mat([[self.number(x, rounded) for x in row] for row in values])

    def diagonal(self, values):
        result = self.mat(len(values), len(values))
        for j, x in enumerate(values):
            result[j, j] = x
        return result

    @staticmethod
    def array(B):
        return np.asarray(B.tolist(), dtype=object)

    @staticmethod
    def sym(B):
        return (B + B.transpose()) / 2

    def state_law(self):
        """Each term holds probability, conditional mean and column variances."""
        net, number = self.net, self.number
        if net.delta_a["distribution"] == "discrete":
            A, D = self.matrix(net.a), self.matrix(net.D)
            modes = [(number(p), A + D * number(x), None)
                     for p, x in zip(net.probabilities, net.xi)]
        else:
            A = self.matrix(net.a, rounded=True)
            variance = [number(0)] * self.n
            for law in net.delta_a["eta"]["groups"]:
                pairs = [(number(p, True), number(x, True))
                         for p, x in zip(law["probabilities"], law["values"])]
                if not sum(p for p, x in pairs).contains(1) or not sum(p*x for p, x in pairs).contains(0):
                    raise ArithmeticError("The column law is not centered and normalized.")
                for col in law["J"]:
                    variance[col-1] = sum(p*x*x for p, x in pairs)
            modes = [(number(p, True), self.matrix(M, rounded=True),
                      None if k == net.nominal_mode else variance)
                     for k, (p, M) in enumerate(zip(net.probabilities, net.a_modes))]
        expected = self.mat(self.n, self.n)
        for prob, M, _ in modes:
            expected += M * prob
        if not sum(p for p, _, _ in modes).contains(1) or not expected.overlaps(A):
            raise ArithmeticError("The state law does not match the nominal matrix.")
        return A, modes

    def state_pullback(self, P):
        """Compute E[A(t).T P A(t)] including independent column residuals."""
        result = self.mat(self.n, self.n)
        for prob, A, variance in self.modes:
            PA = P * A
            term = A.transpose() * PA
            if variance is not None:
                for j, var in enumerate(variance):
                    term[j, j] += var * (term[j, j] - 2*PA[j, j] + P[j, j])
            result += term * prob
        return self.sym(result)

    def input_pullback(self, P):
        """All entry links of one source share its draw, including cross-covariances."""
        return self.mat([[P[int(i), int(j)] * self.second[s][t]
                          for t, j in enumerate(self.entry)] for s, i in enumerate(self.entry)])

    def cost_blocks(self):
        """Rebuild the condensed half-gradient Kd + Fa without float moments."""
        net, h, m = self.net, self.net.horizon, self.m
        Q, R, future = (self.diagonal([self.number(x) for x in M.diagonal()])
                        for M in (net.q, net.r, net.p_f))
        powers = [self.identity]
        for _ in range(h):
            powers.append(powers[-1] * self.A)
        K = np.zeros((h*m, h*m), dtype=object)
        F = np.zeros((h*m, self.n), dtype=object)
        for i in reversed(range(h)):
            row = self.B.transpose() * future
            ix = slice(i*m, (i+1)*m)
            F[ix] = self.array(row * powers[i+1])
            K[ix, ix] = self.array(R + self.input_pullback(future))
            for j in range(i):
                jx = slice(j*m, (j+1)*m)
                block = self.array(row * powers[i-j] * self.B)
                K[ix, jx], K[jx, ix] = block, block.T
            if i:
                future = Q + self.state_pullback(future)
        lift = self.mat(np.kron(np.eye(h, dtype=int), self.array(self.step)).tolist())
        K = self.sym(lift.transpose() * self.mat(K.tolist()) * lift)
        F = lift.transpose() * self.mat(F.tolist())
        return K, F

    def positive(self, B):
        """Prove B > floor*I by interval diagonal dominance of B - L L.T."""
        approx = np.array(B.tolist(), dtype=float)
        shift = np.linalg.eigvalsh(approx)[0] / 2
        if not shift > 0:
            raise ArithmeticError("No positive numerical margin for the interval proof.")
        # The floating factor only proposes a witness. The proof evaluates
        # the residual, including its rounding error, entirely in Arb.
        L = self.mat(np.linalg.cholesky(approx - shift*np.eye(len(approx))).tolist())
        floor = Fraction(float(shift / 2))
        residual = B - L * L.transpose()
        for i, row in enumerate(residual.tolist()):
            if not row[i] > self.number(floor) + sum(abs(x) for j, x in enumerate(row) if j != i):
                raise ArithmeticError("Interval diagonal dominance could not be certified.")
        return floor

    def metric_bounds(self, P):
        values = np.linalg.eigvalsh(np.array(P.tolist(), dtype=float))
        lo = Fraction(str(values[0] * (1. - 1.e-6)))
        hi = Fraction(str(values[-1] * (1. + 1.e-6)))
        if not 0 < lo < hi:
            raise ArithmeticError("No positive lower bound for the metric.")
        self.positive(P - self.identity * self.number(lo))
        self.positive(self.identity * self.number(hi) - P)
        return lo, hi

    def verify(self, certificate, rate):
        """Eliminate fixed faces. A single all-free mask is the global LMI."""
        P, masks, weights = map(np.asarray, certificate)
        net = self.net
        sizes = tuple(net.sizes) * net.horizon
        group = np.repeat(np.arange(len(sizes)), np.tile(np.asarray(net.sizes)-1, net.horizon))
        if (P.shape != (self.n, self.n) or not np.array_equal(P, P.T)
                or not np.isfinite(P).all() or masks.ndim != 2 or not len(masks)
                or masks.shape[1] != len(sizes) or not np.issubdtype(masks.dtype, np.integer)
                or masks.shape != weights.shape or not np.isfinite(weights).all()
                or np.any(weights < 0) or np.any(weights[masks >= 0] != 0)):
            raise ValueError("Invalid metric, face partition or multipliers.")
        _check_cover(sizes, masks)
        P = self.mat([[self.number(Fraction(float(v))) for v in row] for row in P])
        lo, hi = self.metric_bounds(P)
        base = self.number(rate) * P - self.state_pullback(P)
        cross = self.B.transpose() * P * self.A
        noise = self.input_pullback(P)
        tail = np.zeros((self.m, len(group) - self.step.ncols()), dtype=int)
        step = self.mat(np.hstack((self.array(self.step), tail)).tolist())
        state_row, hessian = self.array(self.F), self.array(self.K)
        margins = []
        for mask, row in zip(masks, weights):
            if np.all(mask[:len(net.sizes)] == 0):
                margins.append(self.positive(base))
                continue
            fixed = _fixed_directions(sizes, mask)
            free = np.flatnonzero(mask[group] < 0)
            # On fixed directions, V.T (K d + F a) = 0. Eliminate their
            # coordinates to obtain the applied split X a + Y z, where z
            # collects all remaining directions. With no fixed faces X = 0.
            if fixed.shape[1]:
                V = self.matrix(fixed.astype(int))
                vk = V.transpose() * self.K
                on_face = self.sym(vk * V)
                fix_state = on_face.solve(V.transpose() * self.F)
                X = -(step * V) * fix_state
                response = cross + noise * X
                upper = self.sym(base - X.transpose()*response - cross.transpose()*X)
            else:
                response, upper = cross, base
            if not len(free):
                margins.append(self.positive(upper))
                continue
            U = self.matrix(np.eye(len(group), dtype=int)[:, free])
            Y = step * U
            Fc = self.mat(state_row[free].tolist())
            Kc = self.mat(hessian[np.ix_(free, free)].tolist())
            if fixed.shape[1]:
                ku = vk * U
                fix_plan = on_face.solve(ku)
                Y -= (step * V) * fix_plan
                Fc -= ku.transpose() * fix_state
                Kc = self.sym(Kc - ku.transpose() * fix_plan)
            L = self.diagonal([self.number(Fraction(float(x))) for x in row[group[free]]])
            W = self.sym(L * Kc) - Y.transpose() * noise * Y
            G = L * Fc / 2 - Y.transpose() * response
            block = np.block([[self.array(upper), self.array(G).T], [self.array(G), self.array(W)]])
            margins.append(self.positive(self.mat(block.tolist())))
        return dict(cases=len(masks), sequences=prod(map(_face_count, sizes)), margin=min(margins),
                    lower=lo, upper=hi, C_star=ceil(hi / lo), rho_star=rate)


def verify_interval_certificate(net, certificate, *, rate=0.98):
    """Return certified bounds for (P, masks, multipliers), or raise on failure.

    The LMI margin is a rational lower bound. The metric bounds lower and
    upper give the integer condition-number bound C_star = ceil(upper/lower).
    """
    from flint import ctx

    rate = Fraction(str(rate))
    if not 0 < rate < 1:
        raise ValueError("The mean-square contraction rate must be between zero and one.")
    with ctx.workprec(160):
        return _IntervalOracle(net).verify(certificate, rate)


def verify_assumption_3_2(net, *, rate=0.98, high_precision=False):
    """Return the certification status, with any failure reason on stderr."""
    try:
        certificate = solve_certificate(net, rate=rate)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        _unresolved(f"Numerical LMI search failed. {exc}")
        return False
    if certificate is None:
        return False
    if high_precision:
        try:
            report = verify_interval_certificate(net, certificate, rate=rate)
        except (ArithmeticError, np.linalg.LinAlgError, ValueError, ImportError) as exc:
            _unresolved(f"160-bit interval verification failed. {exc}")
            return False
        print(f"160-bit interval verification passed. Cases = {report['cases']}, "
              f"tangent sequences = {report['sequences']:,}. "
              f"Certified margin (approx.) = {float(report['margin']):.6g}, "
              f"C_star={report['C_star']}, rho_star={report['rho_star']}.", file=sys.stderr)
    return True


def verify_assumptions(net, *, rate=0.98, high_precision=False):
    """Return one Boolean per assumption, optionally verifying both stability tests."""
    return {
        "Assumption 2": verify_assumption_2(net.a, net.B, net.sizes),
        "Assumption 3.1": verify_assumption_3_1(net.a, high_precision=high_precision),
        "Assumption 3.2": verify_assumption_3_2(net, rate=rate, high_precision=high_precision),
    }


def run_verification(network_dir, *, high_precision=False):
    """Load one network without importing its experiment or training drivers."""
    net = NetworkConfig(Path(network_dir) / "model.json")
    results = verify_assumptions(net, high_precision=high_precision)
    print(json.dumps(results, indent=2))
    return results


def main_verification(entry, argv=None):
    """Check a network root, network folder, model file or local driver path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high-precision", action="store_true",
                        help="Recheck the stability certificate with 160-bit interval arithmetic.")
    args = parser.parse_args(argv)
    root = Path(entry).resolve()
    if root.is_file():
        root = root.parent
    if (root / "network" / "model.json").is_file():
        root = root / "network"
    results = run_verification(root, high_precision=args.high_precision)
    if args.high_precision and not all(results.values()):
        raise SystemExit(1)
    return results
