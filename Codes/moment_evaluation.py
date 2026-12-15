"""Shared moment validation and relative errors for MPC, Xing MALS and ablations.

Coefficient order follows the support in model.json and then the source list.
MPC stores full-split moments as unscaled upper triangles and compact
moments as coefficient matrices. Xing uses upper triangles for every network.
"""

import numpy as np

from moment_coordinates import (
    coefficient_means, conservation_matrix, full_coordinates, operator_gram,
    pack_raw_moment, reduced_operator_map, structured_factors, symmetric_basis,
    symmetric_pairs, unpack_raw_moment,
)


FIRST_MOMENT_METRIC = "coefficient_l2"


def _positive_reference(value):
    if not np.isfinite(value) or value <= 0.:
        raise ArithmeticError("Relative error requires a finite, positive reference norm.")


def _percentage(distance, reference, *, squared=False):
    """Reject nonfinite values before clipping cancellation in a squared norm."""
    _positive_reference(reference)
    if not np.isfinite(distance).all():
        raise ArithmeticError("Nonfinite moment discrepancy.")
    if squared:
        if np.any(distance < -1.e-10 * reference):
            raise ArithmeticError("Negative squared operator error exceeds rounding tolerance.")
        result = 100. * np.sqrt(np.maximum(distance, 0.) / reference)
    else:
        result = 100. * (distance / reference)
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite relative moment error.")
    return result


def relative_mean_error(estimates, truth):
    """Relative Euclidean error in percent, one coefficient per supported entry and source."""
    return _percentage(np.linalg.norm(estimates - truth, axis=-1), np.linalg.norm(truth))


def _check_raw(constraints, mean, raw, *, reduced, separate_at=None):
    """Check the covariance cone and any imposed conservation equations."""
    if raw.shape != (mean.size, mean.size) or not np.isfinite(raw).all():
        raise ArithmeticError("Expected a finite square second moment.")
    if not np.allclose(raw, raw.T, rtol=1.e-12, atol=2.e-11):
        raise ArithmeticError("The fitted second moment is not symmetric.")
    if constraints is not None and len(constraints):
        target = np.broadcast_to(mean, constraints.shape)
        np.testing.assert_allclose(constraints @ raw, target, atol=2.e-9, rtol=0.)
    covariance = raw - np.outer(mean, mean)
    if not np.isfinite(covariance).all():
        raise ArithmeticError("Nonfinite covariance.")
    if separate_at is not None and np.max(np.abs(covariance[:separate_at, separate_at:])) > 2.e-9:
        raise ArithmeticError("The Xing fit violates its separate state and demand covariance blocks.")
    tolerance = 2.e-9 if reduced else 2.e-10 * max(1., np.linalg.norm(covariance, ord=np.inf))
    minimum = np.linalg.eigvalsh(covariance)[0]
    if not np.isfinite(minimum) or not np.isfinite(tolerance) or minimum < -tolerance:
        raise ArithmeticError("The fitted covariance is not positive semidefinite.")


def validate_moments(constraints, mean, raw=None):
    """Validate one reduced-coordinate estimate with weighted conservation."""
    if not np.isfinite(mean).all() or np.min(mean) < -1.e-10:
        raise ValueError("A fitted first coefficient is nonfinite or negative.")
    if len(constraints):
        np.testing.assert_allclose(constraints @ mean, 1., atol=2.e-10, rtol=0.)
    if raw is not None:
        _check_raw(constraints, mean, raw, reduced=True)


def checked_reduced_basis(net):
    """Check weighted conservation for the true moments and each realization."""
    constraints = conservation_matrix(net)
    validate_moments(constraints, net.true_mean, net.true_raw_moment)
    if len(constraints):
        matrices = net.a + net.xi[:, None, None] * net.D if net.scalar_noise else net.a_modes
        for matrix in matrices:
            transfer = net.units[:, None] * matrix / net.units[None, :]
            np.testing.assert_allclose(transfer[:, net.columns].sum(axis=0), 1., atol=2.e-15, rtol=0.)
    return net.reduced_basis, constraints


def validate_full_moments(net, matrices, demands, packed=None, *, xing=False):
    """Check a batch of topology- and conservation-constrained full-split fits."""
    mask = np.zeros((net.n, net.n), dtype=bool)
    mask[tuple(np.asarray(net.pairs).T)] = True
    if np.any(matrices[..., ~mask] != 0.):
        raise ArithmeticError("The fitted state matrix violates structural zeros.")
    means = coefficient_means(net, matrices, demands)
    lower_bound = 0. if xing or packed is None else -2.e-10
    if not np.isfinite(means).all() or means.min() < lower_bound:
        raise ArithmeticError("A fitted mean is nonfinite or violates nonnegativity.")
    constraints = conservation_matrix(net)
    if len(constraints):
        np.testing.assert_allclose(means @ constraints.T, 1., atol=2.e-10, rtol=0.)
    if packed is not None:
        for mean, triangular in zip(means, packed, strict=True):
            raw = unpack_raw_moment(triangular, net.moment_count)
            _check_raw(constraints, mean, raw, reduced=False,
                       separate_at=len(net.pairs) if xing else None)
    return means


def validate_covariance_factors(net, mean, factors, *, conserve):
    """Check the observable mean and the covariance directions for (iv) and (v)."""
    expected = (net.n, net.observable_basis.shape[1])
    if (mean.shape != expected or factors.ndim != 3 or factors.shape[1:] != expected
            or not len(factors) or not np.isfinite(factors).all()):
        raise ValueError("Invalid factorization of the observable raw second moment.")
    np.testing.assert_array_equal(factors[0], mean)
    if conserve and len(net.columns):
        weights = net.units[:, None] / net.totals[None, :]
        sums = (factors[..., net.columns] * weights).sum(axis=1)
        np.testing.assert_allclose(sums[0], 1., atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(sums[1:], 0., atol=1.e-10, rtol=0.)


def observable_errors(net, mean, oracle_mean, delta_second_sq, oracle_second_sq):
    """Percentage errors in the common observable coordinates for all ablation groups."""
    # Identical to the coefficient norm on structured models. Keep every
    # observable coordinate when the fit allows entries outside the support.
    scale = np.sqrt(net.observable_mean_weight)
    first = relative_mean_error((mean * scale).ravel(), (oracle_mean * scale).ravel())
    return np.array([first, _percentage(delta_second_sq, oracle_second_sq, squared=True)])


def check_moments(net, mean, raw, conserving):
    """Check the explicit observable moments of a two-outlet ablation fit."""
    width = net.observable_basis.shape[1]
    if (not net.box_inputs or mean.shape != (net.n, width)
            or raw.shape != (mean.size, mean.size) or not np.isfinite(mean).all()):
        raise ValueError("Invalid explicit ablation moments.")
    # With s binary sources the center is 1/sqrt(2s), the tangent scale
    # is 1/sqrt(2). Nonnegative entries exist iff ||tangents||_1 <= sqrt(s) * center.
    if (mean[:, :net.n].min() < -1.e-10
            or np.any(np.abs(mean[:, net.n + 1:]).sum(axis=1)
                      > np.sqrt(len(net.sources)) * mean[:, net.n] + 1.e-9)):
        raise ArithmeticError("The observable mean violates physical nonnegativity.")
    constraints = None
    if conserving and len(net.columns):
        constraints = np.zeros((len(net.columns), mean.size))
        for k, j in enumerate(net.columns):
            constraints[k, j::width] = net.units / net.totals[k]
        np.testing.assert_allclose(constraints @ mean.ravel(), 1., rtol=0., atol=1.e-10)
    _check_raw(constraints, mean.ravel(), raw, reduced=True)


def _explicit_operator(net, raw):
    """Contract an explicit raw moment against both symmetric matrix bases."""
    n, width = net.n, net.observable_basis.shape[1]
    return np.einsum("aij,ipjq,bpq->ab", symmetric_basis(n), raw.reshape(n, width, n, width),
                     symmetric_basis(width), optimize=True)


def _operator_inner(left, right):
    """Compute the same Frobenius inner product directly from raw moment factors."""
    total = 0.
    for factor in left:
        dot = np.einsum("ij,kij->k", factor, right)
        cross = np.swapaxes(right, 1, 2) @ factor
        total += dot @ dot + np.einsum("kij,kji->", cross, cross)
    return .5 * total


def ablation_reference(net):
    """Build the oracle for all ablation groups in the network's storage format."""
    if net.box_inputs:
        means, raw = full_coordinates(net, net.true_mean, net.true_raw_moment)
        return means[0], _explicit_operator(net, raw)

    # Avoid expanding the large raw moment into a square matrix of size (n * width).
    mean = structured_factors(net, net.true_mean)[0]
    values, vectors = np.linalg.eigh(net.true_raw_moment)
    tolerance = 2.e-13 * np.max(np.abs(values))
    if not np.isfinite(values).all() or values[0] < -tolerance:
        raise ArithmeticError("The oracle raw moment is not positive semidefinite.")
    keep = values > tolerance
    if not np.any(keep):
        raise ArithmeticError("No resolvable positive eigenvalue in the oracle second moment.")
    factors = structured_factors(net, (vectors[:, keep] * np.sqrt(values[keep])).T)
    first_sq = np.sum(mean**2 * net.observable_mean_weight)
    np.testing.assert_allclose(first_sq, net.true_mean @ net.true_mean, rtol=1.e-13)
    return mean, factors, first_sq, _operator_inner(factors, factors)


def ablation_errors(net, mean, raw_or_factors, reference):
    """Score an explicit raw moment or its factors with the same operator norm."""
    if net.box_inputs:
        oracle_mean, operator = reference
        delta = _explicit_operator(net, raw_or_factors) - operator
        delta_sq, second_sq = np.sum(delta**2), np.sum(operator**2)
    else:
        oracle_mean, oracle_factors, _, second_sq = reference
        delta_sq = (_operator_inner(raw_or_factors, raw_or_factors) + second_sq
                    - 2. * _operator_inner(raw_or_factors, oracle_factors))
    return observable_errors(net, mean, oracle_mean, delta_sq, second_sq)


class MomentErrors:
    """Relative first-moment and second-moment operator errors in percent.

    MPC and Xing use the same coefficient vector for a given network.
    The second-moment metric uses a reduced operator or its sparse Gram
    matrix according to the network's input coordinates.
    """

    def __init__(self, net, reference=None, *, joint=True):
        self.net = net
        if reference is None:
            self.mean = net.true_mean
        else:
            self.mean = coefficient_means(net, reference["oracle_modes"][0],
                                          reference["oracle_demand_means"][0])
        self.first_norm = np.linalg.norm(self.mean)
        _positive_reference(self.first_norm)
        if not joint:
            return
        raw = net.true_raw_moment if reference is None else reference["oracle_raw_moment"][0]
        if net.box_inputs:
            self.mapping = reduced_operator_map(net)
            self.left, self.right, self.weights = symmetric_pairs(net.moment_count)
            self.true_operator = self.operator(raw)
            self.second_norm = np.linalg.norm(self.true_operator)
            self.second_norm_sq = self.second_norm**2
        else:
            left, right, self.weights = symmetric_pairs(net.moment_count, diagonal_first=False)
            self.raw = raw[left, right] * self.weights
            self.gram = operator_gram(net)
            self.second_norm_sq = self.raw @ (self.gram @ self.raw)
        _positive_reference(self.second_norm_sq)

    def first_error(self, means):
        return _percentage(np.linalg.norm(means - self.mean, axis=-1), self.first_norm)

    def operator(self, raw):
        """Vectorize the reduced operator with diagonal-first symmetric coordinates."""
        # Direct svec avoids the dense O(p^4) change-of-basis matrix.
        packed = (.5 * raw[self.left, self.right] + .5 * raw[self.right, self.left]) * self.weights
        return self.mapping @ packed

    def operator_error(self, operator):
        return _percentage(np.linalg.norm(operator - self.true_operator), self.second_norm)

    def relative_errors(self, means, raw):
        """Score one reduced fit or a batch of packed full-split fits, including ablations."""
        first = self.first_error(means)
        if self.net.box_inputs:
            return first, self.operator_error(self.operator(raw))
        error = raw * self.weights - self.raw
        squared = np.einsum("ij,ji->i", error, self.gram @ error.T)
        second = _percentage(squared, self.second_norm_sq, squared=True)
        return first, second

    def errors(self, matrices, demands, packed):
        """Validate and score full-split joint MPC. Ablations use relative_errors directly."""
        means = validate_full_moments(self.net, matrices, demands, packed)
        return self.relative_errors(means, packed)

