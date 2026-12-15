"""Paired adaptive MPC with one training loop for all network configurations.

Both policies use exactly the same experiment design, oracle paths and exploration
schedule. Box snapshots are collected in one archive. Full splits are checkpointed
on disk so even a large fitted moment sequence need not fit in memory.
"""

import argparse
from contextlib import contextmanager
from functools import partial
import os

import numpy as np

from proposed_moment_identification import MEAN_SOLVER_ID, IdentificationMode, make_estimator
from moment_coordinates import GlobalMomentFit, ReducedMomentFit, pack_raw_moment, unpack_raw_moment
from moment_evaluation import MomentErrors, checked_reduced_basis, validate_full_moments, validate_moments
from experiment_design import experiment_for, fit_file, save_shard
from stochastic_mpc import build_controller, build_oracle_data


GLOBAL_MOMENT_FIELDS = ("modes", "transition", "demand_means")
# The exploration stream is independent of how often checkpoints are written.
EXPLORATION_DRAW_BATCH = 5000
_JOINT_STATE_FIELDS = ("projected_lift", "nonnegative_mean", "dual_lift", "dual_mean")


def _worker(entry, method, verify, case):
    # Pass only the entry path and small options through spawn, never a test bank.
    run_policy_case(experiment_for(entry, verify=verify), case, joint=method == "joint_moment")


def main_mpc(entry, method, argv=None):
    """Run a selected policy for a network directory or a network-local script."""
    if method not in ("mean_only", "joint_moment"):
        raise ValueError(f"Unknown policy {method}")
    parser = argparse.ArgumentParser(description=f"Train and evaluate {method} MPC.")
    parser.add_argument("--first", type=int, default=1, help="First training case (one-based).")
    parser.add_argument("--last", type=int, help="Last training case, inclusive.")
    parser.add_argument("--jobs", type=int, default=os.getenv("MPC_JOBS") or None)
    parser.add_argument("--verify", action="store_true", help="Also check the archived reference.")
    args = parser.parse_args(argv)
    design = experiment_for(entry, verify=args.verify)
    jobs = design.settings.jobs if args.jobs is None else args.jobs
    last = design.training_count if args.last is None else args.last
    if jobs < 1 or not 1 <= args.first <= last <= design.training_count:
        parser.error(f"Expected 1 <= first <= last <= {design.training_count} and jobs >= 1.")
    design.prepare()
    worker = partial(_worker, entry, method, args.verify)
    design.run_cases(worker, jobs, first=args.first, last=last)
    if all(design.case_file(method, i).is_file() for i in range(design.training_count)):
        export_policy_metrics(design, method)
    output = design.method_dir(method)
    print(f"{method} results saved in {output}", flush=True)
    return output


def _check_fields(saved, expected):
    missing = expected.keys() - set(saved)
    if missing:
        raise ValueError(f"MPC checkpoint lacks required fields: {sorted(missing)}")
    for key, value in expected.items():
        np.testing.assert_array_equal(saved[key], value, err_msg=f"MPC checkpoint: {key}")


def _statistics_metadata(net):
    # Different orthonormal bases can span the same space but index different blocks.
    return dict(schema_version=6, observable_input_basis=net.observable_input_basis)


def _case_metadata(design, case, method):
    return dict(design.case_metadata(case), method=method, refit_every=design.settings.refit_every,
                **_statistics_metadata(design.net))


def _path_metadata(design, case, joint):
    net = design.net
    starts, seeds, _ = design.training_design()
    return dict(_statistics_metadata(net), method="joint_moment" if joint else "mean_only",
                mean_solver_id=MEAN_SOLVER_ID, case=case + 1, seed=seeds[case],
                initial_state=starts[case], ridge=net.ridge, refit_every=design.settings.refit_every,
                block_length=net.block_length, conserve_flow=True, system_signature=design.signature,
                exploration_batch_size=min(design.checkpoints[-1], EXPLORATION_DRAW_BATCH))


@contextmanager
def joint_record(design, case, *, step=None, continuation=False):
    """Read a verified case, a stored joint trajectory segment or its final statistics."""
    path = design.case_file("joint_moment", case)
    if continuation or step is not None:
        if design.net.box_inputs or (continuation and step is not None):
            raise ValueError("Request either a full-split segment or its continuation.")
        directory = path.parent / "adaptive"
        expected = _path_metadata(design, case, True)
        if continuation:
            path = directory / f"continuation-{case:02d}.npz"
            end = design.checkpoints[-1]
            expected.update(step=end, samples=end)
        else:
            path = fit_file(directory, case, step)
            expected.update(training_step=step)
    else:
        expected = _case_metadata(design, case, "joint_moment")
    with np.load(path, allow_pickle=False) as saved:
        _check_fields(saved, expected)
        yield saved


def _has_trajectory(saved):
    fields = {"training_states", "training_splits"}
    present = fields.intersection(saved.files)
    if present and present != fields:
        raise ValueError("Joint-MPC checkpoint contains an incomplete trajectory.")
    return bool(present)


def run_policy_case(design, case, *, joint):
    """Evaluate one method, keeping its checkpoints separate from the other policy."""
    method = "joint_moment" if joint else "mean_only"
    destination = design.case_file(method, case)
    metadata = _case_metadata(design, case, method)
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as saved:
            _check_fields(saved, metadata)
            check_policy_metrics(design, saved, joint=joint)
        if design.net.box_inputs or _completed_prefix(design, case, joint) == design.checkpoints[-1]:
            return
    snapshots = train_mpc(design, case, joint=joint)
    result = evaluate_mpc(design, case, snapshots, joint=joint)
    result["regret"] = ((result["training_cost"] - result["training_oracle_cost"])
                        / np.asarray(design.checkpoints))
    check_policy_metrics(design, result, joint=joint)
    save_shard(destination, **metadata, **result)


def check_policy_metrics(design, result, *, joint):
    """Validate the completed case before committing it or reusing it."""
    count = len(design.checkpoints)
    if ("second_error" in result) != joint:
        raise ValueError("Second-moment error is defined only for joint-moment MPC.")
    names = ["training_cost", "training_oracle_cost", "regret", "first_error"]
    if joint:
        names.append("second_error")
        if design.net.box_inputs:
            steps = design.checkpoints[-1]
            for field, shape in (("training_states", (steps + 1, design.net.n)),
                                 ("training_splits", (steps, design.net.plan_width))):
                path = result[field]
                if path.shape != shape or not np.isfinite(path).all():
                    raise ValueError(f"Invalid joint-MPC trajectory in {field}.")
    for name in names:
        data = result[name]
        if data.shape != (count,) or not np.isfinite(data).all():
            raise ValueError(f"Invalid MPC result in {name}.")
    tests = result["test_cost"]
    if (tests.shape != (count, design.test_count * design.paths_per_start)
            or not np.isfinite(tests).all() or (tests <= 0.).any()):
        raise ValueError("Expected positive test costs on all common paths.")
    regret = (result["training_cost"] - result["training_oracle_cost"]) / design.checkpoints
    np.testing.assert_allclose(result["regret"], regret, rtol=1e-12, atol=1e-10, equal_nan=False)


def export_policy_metrics(design, method):
    """Collect all complete cases of this method without requiring another run."""
    values, oracles = [], []
    for case in range(design.training_count):
        with np.load(design.case_file(method, case), allow_pickle=False) as saved:
            _check_fields(saved, _case_metadata(design, case, method))
            check_policy_metrics(design, saved, joint=method == "joint_moment")
            second = saved["second_error"] if method == "joint_moment" else np.full(len(design.checkpoints), np.nan)
            test = saved["test_cost"].mean(axis=1) / design.test_steps
            values.append(np.column_stack((saved["first_error"], second, saved["regret"], test)))
            oracles.append(saved["training_oracle_cost"])
    design.save_groups(design.method_dir(method), method, design.checkpoints,
                       design.checkpoints, values, oracles)


def exploration_draws(config, exploration_seed, steps, *, batch_size):
    """Preserve the original block decisions and draw order across resumptions."""
    rng = np.random.default_rng(exploration_seed)
    block = config.block_length
    if config.box_inputs:
        starts = np.arange(0, steps, block)
        flags = rng.random(len(starts)) < (1. + starts / 200.)**(-1. / 3.)
        return flags, rng.random((steps, config.plan_width))
    flags, splits = [], []
    for start in range(0, steps, batch_size):
        # A block crossing a batch boundary keeps the decision made at its start.
        first_block = -(-start // block) * block
        starts = np.arange(first_block, start + batch_size, block)
        flags.append(rng.random(len(starts)) < (1. + starts / 200.)**(-1. / 3.))
        samples = [rng.dirichlet(np.ones(size), batch_size) for size in config.sizes]
        splits.append(np.concatenate(samples, axis=1))
    return np.concatenate(flags)[: -(-steps // block)], np.concatenate(splits)[:steps]


def statistic_arrays(estimator):
    """Iterate only over the statistics allocated for the selected estimator."""
    stats = estimator.statistics
    yield "first_gram", stats.first_gram
    yield "first_rhs", stats.first_rhs
    for i, block in enumerate(stats.second_blocks):
        yield f"second_gram_{i}", block
    for i, block in enumerate(stats.second_rhs_blocks):
        yield f"second_rhs_{i}", block


def _pooled_estimation_fields(estimator):
    fields = dict(statistic_arrays(estimator), samples=estimator.samples)
    if estimator.mean_solver is not None:
        solver = estimator.mean_solver
        fields.update(admm_z=solver.state, admm_dual=solver.dual)
    else:
        solver = estimator.solver
        for name, value in zip(_JOINT_STATE_FIELDS, solver.state, strict=True):
            fields[f"admm_{name}"] = value
    fields["admm_rho"] = solver.rho
    return fields


def restore_statistics(estimator, checkpoint, step):
    """Load the same loss blocks for MPC continuation or a topology-only refit."""
    method = "mean_only" if estimator.mean_solver is not None else "joint_moment"
    _check_fields(checkpoint, dict(_statistics_metadata(estimator.net), method=method,
                                   step=step, samples=step))
    targets = dict(statistic_arrays(estimator))
    stored = {key for key in checkpoint if key in ("first_gram", "first_rhs")
              or key.startswith(("second_gram_", "second_rhs_"))}
    if stored != targets.keys():
        raise ValueError("Checkpoint has an incompatible set of moment blocks.")
    for key, target in targets.items():
        source = checkpoint[key]
        if (source.shape != target.shape or source.dtype != target.dtype
                or not np.isfinite(source).all()):
            raise ValueError(f"Checkpoint has incompatible {key} statistics.")
        np.copyto(target, source)
    estimator.samples = int(step)


def _restore_pooled_estimation(estimator, checkpoint, step):
    restore_statistics(estimator, checkpoint, step)
    rho = float(checkpoint["admm_rho"])
    if estimator.mean_solver is not None:
        estimator.mean_solver.restore(checkpoint["admm_z"], checkpoint["admm_dual"], rho)
        return
    solver = estimator.solver
    lift = (solver.width + 1, solver.width + 1)
    vector = (solver.width,)
    state = tuple(checkpoint[f"admm_{name}"].copy() for name in _JOINT_STATE_FIELDS)
    if tuple(a.shape for a in state) != (lift, vector, lift, vector):
        raise ValueError("Checkpoint has incompatible ADMM state dimensions.")
    if not np.isfinite(rho) or rho <= 0. or not all(np.isfinite(a).all() for a in state):
        raise ValueError("Checkpoint has invalid ADMM state or penalty.")
    solver.state = state
    solver.rho = rho


def _continuation_path(design, case, method):
    return design.method_dir(method) / "adaptive" / f"continuation-{case:02d}.npz"


def _completed_prefix(design, case, joint):
    """A continuation is usable only with a complete sequence of matching fits."""
    metadata = _path_metadata(design, case, joint)
    path = _continuation_path(design, case, metadata["method"])
    if not path.is_file():
        return 0
    with np.load(path, allow_pickle=False) as saved:
        _check_fields(saved, metadata)
        done = int(saved["step"])
        if done not in design.checkpoints or int(saved["samples"]) != done:
            raise ValueError("Unexpected continuation step or sample count.")
    for t in design.checkpoints:
        if t > done:
            break
        target = fit_file(path.parent, case, t)
        if not target.is_file():
            return 0
        with np.load(target, allow_pickle=False) as saved:
            _check_fields(saved, dict(metadata, training_step=t))
            if joint and not _has_trajectory(saved):
                return 0
    return done


def _save_segment(directory, case, step, metadata, snapshot):
    """Compare surviving files on replay before attaching a missing trajectory."""
    target = fit_file(directory, case, step)
    fields = dict(metadata, training_step=step, **snapshot)
    if target.is_file():
        with np.load(target, allow_pickle=False) as existing:
            if "training_states" not in fields or _has_trajectory(existing):
                _check_fields(existing, fields)
                return
            trajectory = {"training_states", "training_splits"}
            _check_fields(existing, {k: v for k, v in fields.items() if k not in trajectory})
    save_shard(target, **fields)


def _full_fit(net, snapshot, *, joint, resume=False):
    """Resume with the unrounded raw moment, evaluate with its archived triangle."""
    raw = None
    if joint:
        raw = (snapshot["cached_joint_raw_moment"] if resume else
               unpack_raw_moment(snapshot["joint_raw_moment_packed"], net.moment_count))
    return GlobalMomentFit(supports=(net.coefficient_support,), raw_moment=raw,
                           **{name: snapshot[name] for name in GLOBAL_MOMENT_FIELDS})


def _advance(plant, states, splits, disturbances, check):
    """Use one draw for both policies, retaining the original scalar oracle sum."""
    costs = plant.stage_cost(states, splits)
    if not (plant.config.box_inputs and plant.config.scalar_noise):
        return plant.successors(states, splits, *disturbances), costs
    shock, demands = disturbances
    matrix = plant.transition_matrices(shock)
    following = plant.paired_successors(states, splits, matrix, demands)
    oracle_next = plant.paired_successors(states[1], splits[1], matrix, demands)
    oracle_cost = plant.stage_cost(states[1], splits[1])
    if check:
        np.testing.assert_allclose(following[1], oracle_next, rtol=3e-14, atol=2e-13)
        np.testing.assert_allclose(costs[1], oracle_cost, rtol=3e-14, atol=2e-13)
    following[1], costs[1] = oracle_next, oracle_cost
    return following, costs


def train_mpc(design, case, *, joint):
    """Fit at step one, every refit interval and all evaluation checkpoints.

    The first row follows the learned policy. The second is its paired oracle.
    Full-split archives are streamed to disk at each checkpoint and the exact ADMM
    state is saved at the first checkpoint at or beyond each segment length.
    """
    net, plant = design.net, design.system
    metadata = _path_metadata(design, case, joint)
    initial = metadata["initial_state"]
    continuation = _continuation_path(design, case, metadata["method"])
    checks = design.checkpoints
    steps = checks[-1]
    start = 0 if net.box_inputs else _completed_prefix(design, case, joint)
    snapshots = {}
    if start == steps:
        return snapshots

    oracle = plant.controller(plant.oracle_fit, True, previous_mode=0)
    if net.box_inputs:
        truth = ReducedMomentFit(net.true_mean, net.reduced_basis, net.true_raw_moment)
        reference = oracle.cost if joint else build_oracle_data(net, stochastic=False)
        np.testing.assert_allclose(build_controller(net, truth, joint=joint).cost, reference, atol=1e-9)
    mode = IdentificationMode.JOINT_BOTH if joint else IdentificationMode.MEAN_ONLY
    estimator = make_estimator(net, mode)
    states, totals = np.tile(np.asarray(initial, dtype=float), (2, 1)), np.zeros(2)
    learned_plan = oracle_plan = None
    if start:
        with np.load(continuation, allow_pickle=False) as saved:
            _check_fields(saved, dict(metadata, step=start))
            for target, field in ((states, "states"), (totals, "training_cost")):
                values = saved[field]
                if values.shape != target.shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid continuation field {field}.")
                np.copyto(target, values)
            learned_plan, oracle_plan = saved["learned_plan"], saved["oracle_plan"]
            learned_plan = learned_plan if learned_plan.size else None
            for plan in (learned_plan, oracle_plan):
                if plan is not None and (plan.size != net.horizon * net.plan_width
                                         or not np.isfinite(plan).all()):
                    raise ValueError("Invalid MPC warm start in continuation.")
            _restore_pooled_estimation(estimator, saved, start)
            fit = _full_fit(net, saved, joint=joint, resume=True)
            if joint:
                np.testing.assert_array_equal(pack_raw_moment(fit.raw_moment),
                                              saved["joint_raw_moment_packed"])

    # Sample the final horizon even when resuming. In a scalar-shock model the
    # first demand draw follows the last shock, independent of segment length.
    plant_seed, explore_seed = np.random.SeedSequence(int(metadata["seed"])).spawn(2)
    draws = plant.draws(plant_seed, steps)
    explore, random_splits = exploration_draws(net, explore_seed, steps,
                                              batch_size=metadata["exploration_batch_size"])
    if joint:
        # Only one segment is needed at a time for a sharded trajectory.
        capacity = steps if net.box_inputs else max(np.diff((0, *checks)))
        path_states = np.empty((capacity + 1, net.n))
        path_splits = np.empty((capacity, net.plan_width))
        path_states[0] = states[0]
    last_save = segment = start
    checkpoints = set(checks)
    for t in range(start, steps + 1):
        save = t > start and t in checkpoints
        resumed = t == start and t > 0
        refit = t > 0 and not resumed and (save or t == 1 or t % metadata["refit_every"] == 0)
        if refit:
            fit = estimator.fit()
        if save:
            if net.box_inputs:
                snapshot = dict(mean=fit.mean.copy(), training_cost=totals.copy())
                if joint:
                    snapshot["joint_raw"] = fit.raw_moment.copy()
                snapshots[t] = snapshot
            else:
                snapshot = {name: getattr(fit, name) for name in GLOBAL_MOMENT_FIELDS}
                snapshot["training_cost"] = totals.copy()
                if joint:
                    snapshot["joint_raw_moment_packed"] = pack_raw_moment(fit.raw_moment)
                    payload = dict(snapshot, training_states=path_states[:t - segment + 1],
                                   training_splits=path_splits[:t - segment])
                else:
                    payload = snapshot
                _save_segment(continuation.parent, case, t, metadata, payload)
                if t == steps or t - last_save >= design.settings.segment_steps:
                    state = dict(metadata, step=t, states=states, oracle_plan=oracle_plan,
                                 learned_plan=np.empty(0) if learned_plan is None else learned_plan,
                                 **_pooled_estimation_fields(estimator), **snapshot)
                    if joint:
                        state["cached_joint_raw_moment"] = fit.raw_moment
                    save_shard(continuation, **state)
                    last_save = t
                segment = t
                if joint:
                    path_states[0] = states[0]
            if t == steps:
                break
        if t == 0:
            uniform = (np.full(net.plan_width, .5) if net.box_inputs
                       else 1. / np.asarray(net.sizes)[net.source])
            splits = np.tile(uniform, (2, 1))
        else:
            if refit or resumed:
                controller = plant.controller(fit, joint, previous_mode=0)
            plan = controller.plan(states[0], initial=learned_plan)
            splits = np.empty((2, net.plan_width))
            splits[0] = plan[0]
            learned_plan = controller.shift(plan)
        if explore[t // net.block_length]:
            splits[0] = .5 * splits[0] + .5 * random_splits[t]
        plan = oracle.plan(states[1], initial=oracle_plan)
        splits[1] = plan[0]
        # Preserve each split representation's original oracle warm start.
        oracle_plan = plan if net.box_inputs else oracle.shift(plan)
        following, costs = _advance(plant, states, splits, tuple(a[t] for a in draws),
                                    check=t + 1 in checkpoints)
        totals += costs
        if joint:
            path_states[t - segment + 1] = following[0]
            path_splits[t - segment] = splits[0]
        estimator.observe(states[0], splits[0], following[0])
        states = following

    if net.box_inputs and joint:
        snapshots[steps].update(training_states=path_states, training_splits=path_splits)
    return snapshots


def evaluate_mpc(design, case, snapshots, *, joint):
    """Validate and score one frozen controller per checkpoint on the common bank."""
    net = design.net
    metadata = _path_metadata(design, case, joint)
    directory = design.method_dir(metadata["method"]) / "adaptive"
    if net.box_inputs:
        basis, constraints = checked_reduced_basis(net)
        scorer = MomentErrors(net, joint=joint)
    else:
        with np.load(design.work / "design.npz", allow_pickle=False) as reference:
            scorer = MomentErrors(net, reference, joint=joint)

    first, second, costs, tests = [], [], [], []
    for t in design.checkpoints:
        if net.box_inputs:
            snapshot = snapshots[t]
            mean, raw = snapshot["mean"], snapshot.get("joint_raw")
            validate_moments(constraints, mean, raw)
            if joint:
                error, second_error = scorer.relative_errors(mean, raw)
                second.append(second_error)
            else:
                error = scorer.first_error(mean)
            fit = ReducedMomentFit(mean, basis, raw)
            costs.append(snapshot["training_cost"])
        else:
            with np.load(fit_file(directory, case, t), allow_pickle=False) as saved:
                _check_fields(saved, dict(metadata, training_step=t))
                fit = _full_fit(net, saved, joint=joint)
                costs.append(saved["training_cost"])
                if joint:
                    errors = scorer.errors(fit.modes, fit.demand_means, saved["joint_raw_moment_packed"])
                    error = errors[0][0]
                    second.append(errors[1][0])
                else:
                    means = validate_full_moments(net, fit.modes, fit.demand_means)
                    error = scorer.first_error(means)[0]
        first.append(error)
        policy = design.system.controller(fit, joint, previous_mode=0)
        cross_check = net.box_inputs and case == 0 and t in (design.checkpoints[0], design.checkpoints[-1])
        tests.append(design.test_controller(policy, verify=cross_check))

    learned, reference = np.stack(costs).T
    result = dict(training_cost=learned, training_oracle_cost=reference, first_error=np.asarray(first),
                  test_cost=np.stack(tests))
    if joint:
        result["second_error"] = np.asarray(second)
    if net.box_inputs:
        result["mean"] = np.stack([s["mean"] for s in snapshots.values()])
        if joint:
            result["joint_raw"] = np.stack([s["joint_raw"] for s in snapshots.values()])
            final = snapshots[design.checkpoints[-1]]
            result.update(training_states=final["training_states"], training_splits=final["training_splits"])
    return result
