"""Compare system identification methods on completed joint-MPC trajectories.

The recorded baseline uses estimator (ii). Refit (iii), (iv) and (v) on the
same observations through each budget. Workers own disjoint trajectories.
"""

import argparse
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from covariance_subspace import (
    DenseMomentStatistics, DeviceObservations, check_diagnostics, verify_subspace_fit,
)
from experiment_design import experiment_for, save_shard
from moment_coordinates import (
    coefficient_means, full_coordinates, normalized_observations, pack_raw_moment, structured_factors,
)
from moment_evaluation import ablation_errors, check_moments, validate_covariance_factors
from mpc_training import joint_record, restore_statistics, statistic_arrays
from proposed_moment_identification import IdentificationMode as Mode, make_estimator


# The paper group order differs from the numerical identifiers of the estimators.
METHODS = (Mode.JOINT_BOTH, Mode.JOINT_CONSERVATION, Mode.JOINT_TOPOLOGY, Mode.JOINT_UNSTRUCTURED)
GROUPS = tuple(mode.paper_group for mode in METHODS)
SUBSPACE_MODES = (Mode.JOINT_CONSERVATION, Mode.JOINT_UNSTRUCTURED)
ADMM_FIELDS = ("projected_lift", "nonnegative_mean", "dual_lift", "dual_mean")


@dataclass
class JointPath:
    states: np.ndarray
    splits: np.ndarray
    errors: np.ndarray
    digests: dict
    seed: int

    def observations(self):
        return self.states[:-1], self.splits, self.states[1:]


def _prefix_digests(steps, states, splits):
    """Hash each segment once and include all earlier data in a prefix identity."""
    combined, digests = sha256(), {}
    start = 0
    for stop in steps:
        segment = sha256(np.ascontiguousarray(states[start:stop + 1]).tobytes())
        segment.update(np.ascontiguousarray(splits[start:stop]).tobytes())
        combined.update(segment.digest())
        digests[stop] = combined.hexdigest()
        start = stop
    return digests


def _read_segments(design, case, initial, costs, errors):
    """Join consecutive full-split MPC segments once per training case."""
    net, end = design.net, design.checkpoints[-1]
    x = np.empty((end + 1, net.n))
    u = np.empty((end, net.plan_width))
    x[0] = initial
    start = 0
    for index, step in enumerate(design.checkpoints):
        with joint_record(design, case, step=step) as fit:
            states, splits = fit["training_states"], fit["training_splits"]
            if (states.shape != (step - start + 1, net.n)
                    or splits.shape != (step - start, net.plan_width)):
                raise ValueError(f"Invalid trajectory for case {case + 1} at {step}.")
            np.testing.assert_array_equal(states[0], x[start])
            x[start + 1:step + 1], u[start:step] = states[1:], splits
            np.testing.assert_allclose(fit["training_cost"][0], costs[index], rtol=2.e-12, atol=1.e-6)
            if step in design.ablation_steps:
                mean = coefficient_means(net, fit["modes"][0], fit["demand_means"][0])
                score = design.ablation_scorer.relative_errors(mean[None], fit["joint_raw_moment_packed"])
                np.testing.assert_allclose(np.ravel(score), errors[index], rtol=2.e-12, atol=2.e-11)
        start = step
    with joint_record(design, case, continuation=True) as saved:
        np.testing.assert_array_equal(x[-1], saved["states"][0])
    return x, u


def _load_path(design, case):
    """Validate the joint baseline, inputs and costs before fitting alternatives."""
    net, plant = design.net, design.system
    end = design.checkpoints[-1]
    reported = [design.checkpoints.index(t) for t in design.ablation_steps]
    with joint_record(design, case) as record:
        initial, seed = record["initial"], int(record["seed"])
        costs = record["training_cost"]
        errors = np.column_stack((record["first_error"], record["second_error"]))
        if net.box_inputs:
            x, u = record["training_states"], record["training_splits"]
            means, raw = record["mean"], record["joint_raw"]
            for k in reported:
                score = design.ablation_scorer.relative_errors(means[k], raw[k])
                np.testing.assert_allclose(score, errors[k], rtol=2.e-12, atol=2.e-11)
        else:
            x, u = _read_segments(design, case, initial, costs, errors)
    if (x.shape != (end + 1, net.n) or u.shape != (end, net.plan_width)
            or not np.isfinite(x).all() or not np.isfinite(u).all()
            or np.min(u) < -1.e-10 or np.max(u) > 1. + 1.e-10):
        raise ValueError(f"Invalid states or input fractions for case {case + 1}.")
    np.testing.assert_array_equal(x[0], initial)
    if net.box_inputs and net.scalar_noise:
        xi, demands = plant.draws(np.random.SeedSequence(seed).spawn(2)[0], end)
        predicted = plant.paired_successors(x[:-1], u, plant.transition_matrices(xi), demands)
        np.testing.assert_allclose(predicted, x[1:], rtol=3.e-14, atol=2.e-13)
    elif not net.box_inputs:
        starts = np.cumsum((0, *net.sizes[:-1]))
        np.testing.assert_allclose(np.add.reduceat(u, starts, axis=1), 1., atol=1.e-9, rtol=0.)
    steps = np.asarray(design.checkpoints)
    observed = plant.stage_cost(x[:-1], u).cumsum()[steps - 1]
    np.testing.assert_allclose(observed, costs, rtol=2.e-12, atol=1.e-6, equal_nan=False)
    return JointPath(x, u, errors[reported], _prefix_digests(design.ablation_steps, x, u), seed)


def _restore_endpoint(design, case, data, observations):
    """Verify the saved loss against the trajectory before dropping conservation."""
    net = design.net
    learner = make_estimator(net, Mode.JOINT_TOPOLOGY)
    with joint_record(design, case, continuation=True) as saved:
        restore_statistics(learner, saved, design.ablation_steps[-1])
        mean = coefficient_means(net, saved["modes"][0], saved["demand_means"][0])
        score = design.ablation_scorer.relative_errors(mean[None], saved["joint_raw_moment_packed"])
        np.testing.assert_allclose(np.ravel(score), data.errors[-1], rtol=2.e-12, atol=2.e-11)
    digest = sha256()
    for _, array in statistic_arrays(learner):
        digest.update(array.tobytes())
    f, y = observations
    G, h, H, b = learner.statistics.quadratics()
    penalty = design.ablation_scorer.gram
    for c in np.random.default_rng(80301 + case).normal(size=(3, len(h))):
        c /= np.linalg.norm(c)
        pred = f @ structured_factors(net, c)[0].T
        projection = (pred * y).sum(axis=1)
        packed = learner.solver.pack(np.outer(c, c))
        expected = [c @ h, c @ G @ c, packed @ b, packed @ (H @ packed)]
        measured = [projection.sum(), np.sum(pred**2) + net.ridge * (c @ c), projection @ projection,
                    np.sum(np.sum(pred**2, axis=1)**2) + net.ridge * (packed @ (penalty @ packed))]
        np.testing.assert_allclose(measured, expected, rtol=2.e-10, atol=3.e-10)
    return learner, digest.hexdigest()


def _metadata(design, case, step, mode, data):
    return dict(case=case + 1, steps=step, ridge=design.net.ridge, prefix_digest=data.digests[step],
                observable_input_basis=design.net.observable_input_basis, seed=data.seed,
                group=mode.paper_group, method=mode.value, system_signature=design.signature)


def _check_saved(saved, expected):
    for key, value in expected.items():
        np.testing.assert_array_equal(saved[key], value, err_msg=f"Ablation checkpoint field {key}")


def _check_residuals(residuals):
    if (residuals.shape != (4,) or not np.isfinite(residuals).all()
            or np.any(residuals < 0.) or np.any(residuals[:2] > residuals[2:])):
        raise ArithmeticError("The topology-only ADMM fit failed its residual checks.")


def _restore_admm(solver, saved):
    """Restore the ADMM primal and dual warm start at a completed prefix."""
    state = tuple(saved[key] for key in ADMM_FIELDS)
    matrix, vector = (solver.width + 1, solver.width + 1), (solver.width,)
    rho = float(saved["rho"])
    if (tuple(v.shape for v in state) != (matrix, vector, matrix, vector)
            or not all(np.isfinite(v).all() for v in state) or not np.isfinite(rho) or rho <= 0.):
        raise ValueError("Invalid topology-only ADMM restart.")
    solver.state, solver.rho = state, rho


def _fit_topology(design, learner):
    """Estimate (iii) using only the observed transitions in the current prefix."""
    fit = learner.fit()
    residuals = np.asarray(learner.solver.residuals)
    _check_residuals(residuals)
    net = design.net
    if net.box_inputs:
        mean, raw = full_coordinates(net, fit.mean, fit.raw_moment)
        mean = mean[0]
        check_moments(net, mean, raw, False)
        errors = ablation_errors(net, mean, raw, design.ablation_truth)
    else:
        mean = coefficient_means(net, fit.modes[0], fit.demand_means[0])
        raw = pack_raw_moment(fit.raw_moment)
        errors = np.ravel(design.ablation_scorer.relative_errors(mean[None], raw))
        if (not np.isfinite(mean).all() or np.min(mean) < 0. or not np.isfinite(raw).all()
                or np.linalg.eigvalsh(fit.raw_moment[0] - np.outer(mean, mean))[0] <= -1.e-8):
            raise ArithmeticError("Invalid topology-only fit.")
    return dict(mean=mean, raw=raw, errors=errors, residuals=residuals,
                iterations=learner.solver.iterations)


def _topology_errors(design, case, data, observations):
    """Replay fixed prefix boundaries even if an intermediate fit is already saved."""
    mode = Mode.JOINT_TOPOLOGY
    net, end = design.net, design.ablation_steps[-1]
    learner, start = None, 0
    errors = {}
    for step in design.ablation_steps:
        path = design.ablation_file(case, step, mode)
        meta = _metadata(design, case, step, mode, data)
        # The final fit starts independently. Reuse validated online statistics
        # when they are available, otherwise assemble the entire endpoint directly.
        warm = net.small_problem and step != end
        if step == end:
            learner = None
            if net.box_inputs:
                learner = make_estimator(net, mode)
                learner.observe_segment(data.states, data.splits)
            else:
                learner, meta["statistics_digest"] = _restore_endpoint(design, case, data, observations)
        else:
            if learner is None:
                learner = make_estimator(net, mode)
            learner.observe_segment(data.states[start:step + 1], data.splits[start:step])
            start = step
            if not warm:
                learner.solver.state = learner.solver.rho = None

        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                _check_saved(saved, meta)
                _check_residuals(saved["residuals"])
                if warm:
                    _restore_admm(learner.solver, saved)
                errors[step] = saved["errors"]
            continue
        result = _fit_topology(design, learner)
        if warm:
            result.update(zip(ADMM_FIELDS, learner.solver.state, strict=True))
            result["rho"] = learner.solver.rho
        _validate_errors(result["errors"])
        save_shard(path, **meta, **result)
        errors[step] = result["errors"]
    return errors


def _tolerances(net):
    return dict(gradient_tolerance=1.e-5 if net.small_problem else .006,
                curvature_relative_tolerance=1.e-8 if net.small_problem else 4.e-6)


def _fit_subspace(design, mode, f, y, statistics, observations, progress, metadata):
    """Fit one covariance model using the common data statistics and its own constraints."""
    net = design.net
    options = _tolerances(net)
    resume = None
    if progress.is_file():
        with np.load(progress, allow_pickle=False) as saved:
            _check_saved(saved, metadata)
            resume = (int(saved["iteration"]), saved["numeric_iterate"], saved["eq_dual"])

    def save_start(iteration, iterate, dual):
        save_shard(progress, **metadata, iteration=iteration, numeric_iterate=iterate, eq_dual=dual)

    learner = make_estimator(net, mode, features=f, targets=y, device=observations)
    mean, factors, diagnostics = learner.solve_subspace(
        **options, statistics=statistics, resume=resume, save_start=save_start,
        use_normal_subspace=not net.small_problem and len(f) != design.ablation_steps[-1],
    )
    validate_covariance_factors(net, mean, factors, conserve=mode.conserve_flow)
    if len(factors) != diagnostics[0] + 1:
        raise ArithmeticError("Unexpected number of covariance factors.")
    iterate = learner.final_iterate
    exact, pg, curvature, residual = verify_subspace_fit(learner, iterate, mean, diagnostics, **options)
    result = dict(mean=mean, diagnostics=diagnostics, double_objective=exact,
                  double_projected_gradient=pg, double_curvature=curvature,
                  double_eigen_residual=residual)
    if net.box_inputs:
        flat = factors.reshape(len(factors), -1)
        raw = flat.T @ flat
        check_moments(net, mean, raw, mode.conserve_flow)
        result["raw"] = raw
    else:
        result.update(factors=factors, physical_mean=learner.decode(iterate)[1])
        raw = factors
    result["errors"] = ablation_errors(net, mean, raw, design.ablation_truth)
    return result


def _validate_errors(errors):
    if errors.shape != (2,) or not np.isfinite(errors).all() or np.any(errors < 0.):
        raise ArithmeticError("Expected finite, nonnegative first- and second-moment errors.")


def _subspace_errors(design, case, data, observations, device):
    """A single growing Gramian serves two independent fits at each budget."""
    f, y = observations
    net, steps = design.net, design.ablation_steps
    pending = [step for step in steps if any(
        not design.ablation_file(case, step, mode).is_file() for mode in SUBSPACE_MODES)]
    last_needed = max(pending, default=0)
    results, statistics = {}, None
    for step in steps:
        if step <= last_needed:
            if statistics is None:
                statistics = DenseMomentStatistics(f, y, net.ridge, stop=step)
            else:
                statistics.extend(step)
        acceleration = None
        for mode in SUBSPACE_MODES:
            path = design.ablation_file(case, step, mode)
            meta = _metadata(design, case, step, mode, data)
            meta.update(_tolerances(net), backend=device or "numpy")
            if path.is_file():
                with np.load(path, allow_pickle=False) as saved:
                    _check_saved(saved, meta)
                    check_diagnostics(float(saved["double_projected_gradient"]),
                                      float(saved["double_curvature"]),
                                      float(saved["double_eigen_residual"]),
                                      float(saved["diagnostics"][4]), **_tolerances(net))
                    results[step, mode] = saved["errors"]
                continue
            if device is not None and acceleration is None:
                acceleration = DeviceObservations(f[:step], y[:step], device)
            progress = path.with_suffix(".progress.npz")
            result = _fit_subspace(design, mode, f[:step], y[:step], statistics,
                                   acceleration, progress, meta)
            _validate_errors(result["errors"])
            save_shard(path, **meta, **result)
            progress.unlink(missing_ok=True)
            results[step, mode] = result["errors"]
    return results


@contextmanager
def _case_lock(directory, case):
    """Protect each resumable trajectory from overlapping process pools."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".trajectory-locks").open("a+b") as locks:
        if os.name == "nt":
            import msvcrt
            locks.seek(case)
            msvcrt.locking(locks.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.lockf(locks, fcntl.LOCK_EX, 1, case)
        yield


def _fit_case(entry, device, signature, case):
    design = experiment_for(entry)
    if design.signature != signature:
        raise ValueError("Experiment design changed during the ablation.")
    with _case_lock(design.ablation_root, case):
        data = _load_path(design, case)
        observations = normalized_observations(design.net, *data.observations())
        topology = _topology_errors(design, case, data, observations)
        subspace = _subspace_errors(design, case, data, observations, device)
        rows = []
        for k, step in enumerate(design.ablation_steps):
            row = [data.errors[k], subspace[step, Mode.JOINT_CONSERVATION],
                   topology[step], subspace[step, Mode.JOINT_UNSTRUCTURED]]
            for values in row:
                _validate_errors(values)
            rows.append(np.stack(row))
        return np.stack(rows), [data.digests[t] for t in design.ablation_steps]


@contextmanager
def _csv_writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            yield csv.writer(stream)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def summarize(design, records):
    """Aggregate validated case rows in the order of the training starts."""
    steps, count = design.ablation_steps, design.training_count
    errors = np.stack([row[0] for row in records], axis=1)
    signatures = np.asarray([row[1] for row in records]).T
    if (errors.shape != (len(steps), count, len(METHODS), 2)
            or signatures.shape != (len(steps), count) or not np.isfinite(errors).all()):
        raise ValueError("Invalid ablation records.")
    if any(len(set(row)) != count for row in signatures):
        raise ValueError("Repeated training trajectories in the ablation summary.")
    means = errors.mean(axis=1)
    se = errors.std(axis=1, ddof=1) / np.sqrt(count) if count > 1 else np.zeros_like(means)
    out = design.ablation_root / "prefixes"
    with _csv_writer(out / "comparison.csv") as writer:
        writer.writerow(["training_steps", "group", "flow_conservation", "topology_and_shared_demand",
                         "trajectories", "first_moment_error_pct_mean", "first_moment_error_pct_se",
                         "second_moment_error_pct_mean", "second_moment_error_pct_se", "system_signature"])
        for k, step in enumerate(steps):
            for j, mode in enumerate(METHODS):
                stats = np.column_stack((means[k, j], se[k, j])).ravel()
                writer.writerow([step, mode.paper_group, mode.conserve_flow,
                                 mode not in SUBSPACE_MODES, count, *stats, design.signature])
    with _csv_writer(out / "individual_errors.csv") as writer:
        writer.writerow(["trajectory", "transitions", "data_sha256"] +
                        [f"{g}_{moment}_error_pct" for g in GROUPS for moment in ("first", "second")]
                        + ["system_signature"])
        for k, step in enumerate(steps):
            for case in range(count):
                writer.writerow([case + 1, step, signatures[k, case], *errors[k, case].ravel(),
                                 design.signature])
    return out / "comparison.csv"


def _worker_limit(net, requested):
    """Conservatively budget concurrent Gramians and temporary factorization arrays."""
    n, f = net.n, net.observable_basis.shape[1]
    p, q = f * (f + 1) // 2, n * (n + 1) // 2
    per_worker = 8 * (3 * p*p + 4 * p*q + 2 * (n*f)**2)
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        ram = 0
    if ram <= 0:
        return 1 if per_worker > 512 * 1024**2 else requested
    return min(requested, max(1, ram // (4 * per_worker)))


def main_ablation(entry, argv=None):
    """Use completed joint-MPC paths. No training or oracle reruns are started here."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, help="Maximum number of parallel trajectories.")
    parser.add_argument("--device", choices=("cpu", "mps"),
                        help="Optional PyTorch acceleration. Default is NumPy float64.")
    parser.add_argument("--verify", action="store_true", help="Check the archived design and oracle.")
    args = parser.parse_args(argv)
    entry = Path(entry).resolve()
    design = experiment_for(entry, verify=args.verify)
    jobs = design.settings.jobs if args.jobs is None else args.jobs
    if jobs < 1:
        parser.error("--jobs must be positive.")
    missing = [case + 1 for case in range(design.training_count)
               if not design.case_file("joint_moment", case).is_file()]
    if missing:
        raise FileNotFoundError(f"Run joint-moment MPC first. Missing training cases {missing}.")
    design.validate_design()
    workers = _worker_limit(design.net, min(jobs, design.training_count))
    records = design.run_cases(partial(_fit_case, entry, args.device, design.signature), workers)
    result = summarize(design, records)
    from plot_comparison import main_plot
    main_plot(entry, ["ablation", "--source", "run"] + (["--verify"] if args.verify else []))
    return result
