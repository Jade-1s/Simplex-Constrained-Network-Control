"""Atomic result storage and protocol identifiers shared by all experiment stages."""

import csv
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from moment_evaluation import FIRST_MOMENT_METRIC
from proposed_moment_identification import MEAN_SOLVER_ID


METRIC_VERSION = "coefficient_operator_v2"
METRICS = ("first_moment_error_pct", "second_moment_error_pct",
           "training_regret_per_step", "test_cost_per_step")
MPC_METHODS = ("mean_only", "joint_moment")


# Keep the two published runs addressable after the signature namespace change.
# Match the complete digest so any change to the design still selects a new run.
_ARCHIVED_RUN_IDS = {
    "0b9042b5c5129ef5412fd1903baa87c706ce4241945af9c99b4d5f6d5a300e24":
        "aa2250824fdafdd30748d27ba55613dfb9aaac9d2558bf521487a770ae767921",
    "8f08608ac337a7f412089d7701b5c464edfadd82a72ae32bb8c711e0b4eb3cab":
        "06a1a163621077c8c83e64e4cb3f73b30c60cd03b548fb6c11d3784e8d86e9d0",
}


def training_system_signature(plant, oracle, protocol=""):
    """Fingerprint every paired run, including both noise laws, budgets and method versions."""
    net = plant.config
    digest = sha256()
    for key in ("numerical_experiments_v3", net.model_digest, protocol, MEAN_SOLVER_ID,
                METRIC_VERSION, net.box_inputs, net.use_dense, oracle.horizon):
        digest.update(repr(key).encode() + b"\0")
    for value in (net.observable_input_basis, *oracle.matrices.values()):
        array = np.ascontiguousarray(value)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    fingerprint = digest.hexdigest()
    return _ARCHIVED_RUN_IDS.get(fingerprint, fingerprint)


def fit_file(directory, case, step):
    """Full-coordinate fits retain zero-based training indices on disk."""
    return directory / f"fit-{case:02d}-{step:05d}.npz"


def save_shard(path, *, compressed=False, **fields):
    """Publish a complete NPZ atomically, including for concurrent design creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        writer = np.savez_compressed if compressed else np.savez
        writer(tmp, **fields)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_groups(design, output, method, budgets, lengths, values, oracle_costs):
    """Export per-start measurements for the comparison stage, in a common order."""
    xing = method in ("dense", "sparse")
    if not xing and method not in MPC_METHODS:
        raise ValueError(f"Unknown experiment {method}")
    values, oracle_costs = np.asarray(values), np.asarray(oracle_costs)
    shape = (design.training_count, len(budgets))
    if (values.shape != (*shape, len(METRICS)) or oracle_costs.shape != shape
            or len(lengths) != len(budgets) or not np.isfinite(oracle_costs).all()
            or (oracle_costs <= 0).any()):
        raise ValueError("Invalid per-start measurements or paired oracle costs.")
    if method == "mean_only" and not np.isnan(values[:, :, 1]).all():
        raise ValueError("Mean-only MPC has no second-moment estimate.")
    present = (0, 2, 3) if method == "mean_only" else (0, 1, 2, 3)
    if not np.isfinite(values[:, :, present]).all() or (values[:, :, 3] <= 0).any():
        raise ValueError("Expected finite metrics and positive test costs.")
    output.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=output, mode="w", newline="", suffix=".csv", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(("group", "training_initial_state_id", "xing_mode" if xing else "method",
                             "samples_per_policy", "steps_per_trajectory", *METRICS,
                             "oracle_training_cost", "system_signature", "first_moment_metric",
                             "block_length", "ridge", "metric_version"))
            for i, samples in enumerate(values):
                for k, (budget, length) in enumerate(zip(budgets, lengths, strict=True)):
                    row = samples[k].tolist()
                    if method == "mean_only":
                        row[1] = ""
                    writer.writerow((i + 1, i + 1, method, budget, length, *row,
                                     oracle_costs[i, k], design.signature, FIRST_MOMENT_METRIC,
                                     design.net.block_length, design.net.ridge, METRIC_VERSION))
        temp.replace(output / "groups.csv")
    finally:
        temp.unlink(missing_ok=True)
