"""Shared coefficient, observable and symmetric coordinates for network models.

All estimators use the physical order [A on P, one b per source]. The
observable regression uses the orthonormal augmented simplex basis. Archives
store either square moments or unscaled upper triangles, never scaled svecs.
No simulator, estimator or controller imports are needed here.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix


@dataclass(frozen=True)
class ReducedMomentFit:
    """Coefficient means and optional raw second moment in the reduced input basis."""

    mean: np.ndarray
    basis: np.ndarray
    raw_moment: np.ndarray | None = None


@dataclass(frozen=True)
class GlobalMomentFit:
    """Raw coefficient moments and their positions in the full split coordinates."""

    modes: np.ndarray
    transition: np.ndarray
    demand_means: np.ndarray
    supports: tuple
    raw_moment: np.ndarray | None = None


def symmetric_basis(size):
    """Orthonormal svec basis, diagonal entries first as in the MPC error maps."""
    left, right = np.triu_indices(size, 1)
    count = size + len(left)
    basis = np.zeros((count, size, size))
    diag = np.arange(size)
    basis[diag, diag, diag] = 1.
    off = np.arange(size, count)
    basis[off, left, right] = basis[off, right, left] = 1. / np.sqrt(2.)
    return basis


def pack_raw_moment(raw):
    """Store symmetric coefficient matrices in unscaled upper-triangle order."""
    if raw.ndim < 2 or raw.shape[-1] != raw.shape[-2]:
        raise ValueError("Expected square moment matrices.")
    left, right = np.triu_indices(raw.shape[-1])
    return raw[..., left, right]


def unpack_raw_moment(packed, order):
    """Recover each coefficient matrix from its stored upper triangle."""
    if packed.ndim < 1 or packed.shape[-1] != order * (order + 1) // 2:
        raise ValueError("Unexpected width for a packed coefficient moment.")
    left, right = np.triu_indices(order)
    raw = np.empty((*packed.shape[:-1], order, order), dtype=packed.dtype)
    raw[..., left, right] = raw[..., right, left] = packed
    return raw


def coefficient_means(net, matrices, demands):
    """Gather supported entries of A and one demand mean per source."""
    rows, cols = np.asarray(net.pairs).T
    return np.concatenate((matrices[..., rows, cols], demands), axis=-1)


def structured_factors(net, values):
    """Map each supported coefficient vector to its matrix [A, B O_tilde]."""
    values = np.atleast_2d(values)
    if values.ndim != 2 or values.shape[1] != net.moment_count:
        raise ValueError("Expected one vector of supported coefficients per row.")
    rows, columns, indices = net.coefficient_support
    physical = np.zeros((len(values), net.n, net.observable_basis.shape[0]))
    physical[:, rows, columns] = values[:, indices]
    return physical @ net.observable_basis


def full_coordinates(net, mean, raw):
    """Expand a small structured fit to a batch of means and one square raw moment."""
    basis = net.reduced_basis.reshape(net.moment_count, -1)
    means = (mean @ basis).reshape(-1, net.n, net.observable_basis.shape[1])
    return means, basis.T @ raw @ basis


def conservation_matrix(net):
    """Return C for C theta = 1, in the order [A on P, shared demands]."""
    rows, cols = np.asarray(net.pairs).T
    matrix = np.zeros((len(net.columns), net.moment_count))
    for k, col in enumerate(net.columns):
        group = np.flatnonzero(cols == col)
        matrix[k, group] = net.units[rows[group]] / net.totals[k]
    return matrix


def conservation_scaling(net):
    """Convert disjoint weighted sums to simplices while keeping demands unscaled."""
    constraints = conservation_matrix(net)
    groups = tuple(np.flatnonzero(row) for row in constraints)
    inverse_scale = np.ones(net.moment_count)
    for group, row in zip(groups, constraints, strict=True):
        inverse_scale[group] = 1. / row[group]
    return groups, inverse_scale


def normalized_observations(net, states, splits, successors):
    """Equation (29) for a single transition or a batch with time along axis 0."""
    states, splits, successors = (np.asarray(field, dtype=float) for field in
                                  (states, splits, successors))
    if (states.ndim not in (1, 2) or states.shape != successors.shape or states.shape[-1] != net.n
            or splits.shape != (*states.shape[:-1], net.plan_width)):
        raise ValueError("State, split and successor dimensions do not match the network.")
    if not all(np.isfinite(field).all() for field in (states, splits, successors)):
        raise ValueError("Expected finite network observations.")
    # The controller may store just the first fraction of each two-outlet source.
    # Both regressions use the same augmented tangent coordinates, including the center.
    if net.box_inputs:
        splits = np.stack((splits, 1. - splits), axis=-1).reshape(
            *states.shape[:-1], len(net.source))
    inputs = splits @ net.observable_input_basis
    scale = np.sqrt(1. + len(net.sources) + np.sum(states**2, axis=-1, keepdims=True))
    if not np.isfinite(scale).all():
        raise ArithmeticError("The observation normalization overflowed.")
    return np.concatenate((states, inputs), axis=-1) / scale, successors / scale


def symmetric_pairs(size, *, diagonal_first=True):
    """Paper svec order for features and responses. Allow the solver's packed order."""
    if diagonal_first:
        diag = np.arange(size)
        i, j = np.triu_indices(size, 1)
        left, right = np.r_[diag, i], np.r_[diag, j]
    else:
        left, right = np.triu_indices(size)
    return left, right, np.where(left == right, 1., np.sqrt(2.))


def _pair_lookup(size, *, diagonal_first=True):
    left, right, weights = symmetric_pairs(size, diagonal_first=diagonal_first)
    index = np.empty((size, size), dtype=np.intp)
    index[left, right] = index[right, left] = np.arange(len(left))
    return index, weights


@dataclass(frozen=True)
class _RowMap:
    """The supported regression row is weights @ coefficients[parameters]."""
    features: np.ndarray
    parameters: np.ndarray
    weights: np.ndarray


@cache
def _mean_rows(net):
    """Sparse rows of [A, B O_tilde] in the physical parameter order of L_r."""
    outputs, columns, ids = net.coefficient_support
    rows = []
    for i in range(net.n):
        use = outputs == i
        parameters, local = np.unique(ids[use], return_inverse=True)
        images = np.zeros((len(parameters), net.observable_basis.shape[1]))
        np.add.at(images, local, net.observable_basis[columns[use]])
        features = np.flatnonzero(np.any(images, axis=0))
        rows.append(_RowMap(features, parameters, images[:, features].T))
    return tuple(rows)


def _operator_row(left, right, output_weight, feature_lookup, parameter_lookup):
    """Expand the polynomial in (24) before deciding which columns belong to J_i."""
    feature_index, feature_weights = feature_lookup
    parameter_index, parameter_weights = parameter_lookup
    p, a = np.nonzero(left.weights)
    q, b = np.nonzero(right.weights)
    features = feature_index[left.features[p, None], right.features[q]]
    parameters = parameter_index[left.parameters[a, None], right.parameters[b]]
    # An ordered product contributes w_ij / (w_pq w_ab) in orthonormal coordinates.
    terms = output_weight * left.weights[p, a][:, None] * right.weights[q, b]
    terms /= feature_weights[features] * parameter_weights[parameters]
    features, rows = np.unique(features.ravel(), return_inverse=True)
    parameters, cols = np.unique(parameters.ravel(), return_inverse=True)
    weights = np.zeros((len(features), len(parameters)))
    np.add.at(weights, (rows, cols), terms.ravel())
    # Shared demands can cancel two contributions to the same monomial.
    # Only suppress roundoff relative to the terms that formed that entry.
    magnitudes = np.zeros_like(weights)
    np.add.at(magnitudes, (rows, cols), np.abs(terms.ravel()))
    weights[np.abs(weights) <= 8 * np.finfo(float).eps * magnitudes] = 0.
    keep_f, keep_p = np.any(weights, axis=1), np.any(weights, axis=0)
    return _RowMap(features[keep_f], parameters[keep_p], weights[np.ix_(keep_f, keep_p)])


@dataclass(frozen=True)
class _RowBlock:
    """Independent output rows of equal dimensions, grouped for batched products."""
    outputs: np.ndarray
    features: np.ndarray
    parameters: np.ndarray
    weights: np.ndarray


def _group_rows(rows):
    groups = defaultdict(list)
    for output, row in enumerate(rows):
        if row.features.size:
            groups[row.weights.shape].append((output, row))
    return tuple(_RowBlock(np.array([i for i, _ in group]),
                           np.stack([r.features for _, r in group]),
                           np.stack([r.parameters for _, r in group]),
                           np.stack([r.weights for _, r in group]))
                 for group in groups.values())


@cache
def mean_structure(net):
    """Allocate only the coefficient pairs that occur together in a row of L_r."""
    blocks = _group_rows(_mean_rows(net))
    keys = [net.moment_count * b.parameters[:, :, None] + b.parameters[:, None, :]
            for b in blocks]
    diagonal = np.arange(net.moment_count) * (net.moment_count + 1)
    indices = np.unique(np.concatenate([diagonal, *(key.ravel() for key in keys)]))
    slots = tuple(np.searchsorted(indices, key) for key in keys)
    return blocks, indices, slots


@dataclass(frozen=True)
class _SecondStructure:
    inputs: tuple
    outputs: tuple
    blocks: tuple
    parameter_rows: np.ndarray
    gram_rows: np.ndarray
    column_pointers: np.ndarray
    gram_lookup: np.ndarray

    def scatter_gram(self, contributions):
        """Sum the per-output M_i' G_i M_i entries into one CSC matrix."""
        count = len(self.column_pointers) - 1
        values = np.bincount(self.gram_lookup, contributions, minlength=len(self.gram_rows))
        return csc_matrix((values, self.gram_rows, self.column_pointers), shape=(count, count))


@cache
def second_structure(net):
    """Compute sorted J_i, their maps to the PSD lift and the sparse scatter once."""
    width = net.observable_basis.shape[1]
    inputs = symmetric_pairs(width)
    outputs = symmetric_pairs(net.n)
    feature_lookup = _pair_lookup(width)
    parameter_lookup = _pair_lookup(net.moment_count, diagonal_first=net.box_inputs)
    rows = _mean_rows(net)
    blocks = _group_rows(
        _operator_row(rows[i], rows[j], weight, feature_lookup, parameter_lookup)
        for i, j, weight in zip(*outputs, strict=True)
    )

    # Column-major keys sum contributions of shared coefficients directly into CSC.
    count = len(parameter_lookup[1])
    keys = [(count * block.parameters[:, None, :] + block.parameters[:, :, None]).ravel()
            for block in blocks]
    unique, lookup = np.unique(np.concatenate(keys), return_inverse=True)
    columns, row_indices = np.divmod(unique, count)
    pointers = np.r_[0, np.bincount(columns, minlength=count).cumsum()].astype(np.int32)
    parameter_rows = np.concatenate([block.parameters.ravel() for block in blocks])
    return _SecondStructure(inputs, outputs, blocks, parameter_rows,
                            row_indices.astype(np.int32), pointers, lookup)


@cache
def reduced_operator_map(net):
    """Vectorize the observable operator in input-major order for explicit scoring."""
    structure = second_structure(net)
    n_inputs, n_outputs = len(structure.inputs[0]), len(structure.outputs[0])
    rows, cols, values = [], [], []
    for block in structure.blocks:
        k, i, j = np.nonzero(block.weights)
        rows.append(block.features[k, i] * n_outputs + block.outputs[k])
        cols.append(block.parameters[k, j])
        values.append(block.weights[k, i, j])
    return csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_inputs * n_outputs, len(structure.column_pointers) - 1))


@cache
def operator_gram(net):
    """Pull back the identity on observable operator space without a fitted model."""
    structure = second_structure(net)
    entries = [(b.weights.transpose(0, 2, 1) @ b.weights).ravel() for b in structure.blocks]
    return structure.scatter_gram(np.concatenate(entries))
