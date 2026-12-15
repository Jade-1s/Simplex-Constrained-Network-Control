"""Fit, evaluate and check Xing MALS with N paired paths per training start."""

import argparse
from functools import partial
import os

import numpy as np

from experiment_design import experiment_for, save_shard
from moment_coordinates import pack_raw_moment, symmetric_basis, unpack_raw_moment
from moment_evaluation import FIRST_MOMENT_METRIC, MomentErrors, validate_full_moments
from proposed_moment_identification import MEAN_SOLVER_ID
from stochastic_mpc import build_xing_controller
from xing_mals import fit_xing_mals, generate_open_loop, input_schedule, replicate_seeds, xing_solver


def _check_fields(saved, expected):
    for key, value in expected.items():
        np.testing.assert_array_equal(saved[key], value, err_msg=key)


def _parameters(design):
    """Use total transitions as the comparison budget in every network."""
    settings = design.settings
    paths = settings.xing_trajectories
    budgets = np.asarray(settings.xing_budgets, dtype=np.int64)
    if (paths < 1 or budgets.ndim != 1 or not budgets.size or np.any(budgets <= 0)
            or np.any(np.diff(budgets) <= 0) or np.any(budgets % paths)
            or not set(budgets).issubset(design.checkpoints)):
        raise ValueError("Xing requires increasing MPC budgets divisible by its trajectory count.")
    return dict(xing_mode=settings.xing_mode, samples_per_policy=budgets,
                steps_per_trajectory=budgets // paths, paths_per_training_initial_state=paths,
                first_stage_ridge=design.net.ridge, second_stage_ridge=design.net.ridge,
                first_moment_metric=FIRST_MOMENT_METRIC, mean_solver_id=MEAN_SOLVER_ID,
                conserve_flow=True, nonnegative_a=True, nonnegative_demands=True,
                system_signature=design.signature)


def _prepare(design, metadata):
    """Record the input law and paired streams independently of any MPC training."""
    starts, seeds, input_seeds = design.training_design()
    count = metadata["paths_per_training_initial_state"]
    plant = replicate_seeds(seeds, count)
    inputs = replicate_seeds(input_seeds, count)
    streams = np.concatenate((plant.ravel(), inputs.ravel()))
    if (np.unique(streams).size != streams.size
            or np.intersect1d(streams, design.testing_seeds().astype(np.uint64)).size):
        raise ValueError("The training replicates require distinct plant and input seeds.")
    schedule = input_schedule(design.net)
    expected = dict(metadata, training_initial_states=starts, path_plant_seeds=plant,
                    path_input_seeds=inputs, xing_input_alpha=schedule.alpha,
                    xing_input_mean=schedule.mean, xing_input_raw=schedule.raw)
    if schedule.beta is not None:
        expected["xing_input_beta"] = schedule.beta
    design.prepare()
    path = design.xing_results(metadata["xing_mode"]) / "design.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            _check_fields(saved, expected)
    else:
        save_shard(path, **expected)


def _full_operator(fit, solver):
    """Independently evaluate the compact noise operators on a joint symmetric basis."""
    a, b = fit.state_matrix, solver.input_matrix(fit.demands)
    n, m = b.shape
    joint = symmetric_basis(n + m)
    state = solver.dense_maps.state_coordinates
    inputs = solver.dense_maps.input_coordinates
    mean = np.column_stack((a, b))
    nominal = (mean @ joint @ mean.T).reshape(len(joint), -1)
    x = joint[:, :n, :n].reshape(len(joint), -1) @ state.T
    u = joint[:, n:, n:].reshape(len(joint), -1) @ inputs.T
    return (nominal @ state.T + x @ fit.state_noise.T + u @ fit.demand_noise.T).ravel()


def _training_costs(system, data, lengths):
    """Replay each open-loop path's exact disturbances under the true oracle."""
    shape = (len(lengths), len(data.states))
    costs, oracles = np.empty(shape), np.empty(shape)
    for j, (states, splits, draws) in enumerate(zip(data.states, data.splits, data.draws, strict=True)):
        costs[:, j] = system.stage_cost(states[:-1], splits).cumsum()[lengths - 1]
        if system.config.box_inputs:
            # Reproduce the unshifted warm start used by compact adaptive training.
            bank = (states[:1], *(field[None] for field in draws))
            policy = system.controller(system.oracle_fit)
            oracles[:, j] = system.rollout(policy, bank, checkpoints=lengths)[0]
        else:
            oracles[:, j] = system.oracle_totals(states[0], draws)[lengths - 1]
    return costs, oracles


def _group_metadata(metadata, case, initial, plant, inputs):
    return dict(metadata, group=case + 1, training_initial_state_id=case + 1,
                initial=initial, path_plant_seeds=plant, path_input_seeds=inputs)


def _group_file(design, case):
    return design.xing_results(design.settings.xing_mode) / f"group-{case + 1:02d}.npz"


def _fit_group(entry, verify, signature, case):
    design = experiment_for(entry, verify=verify)
    if design.signature != signature:
        raise ValueError("Experiment settings changed during the Xing run.")
    path = _group_file(design, case)
    net, system = design.net, design.system
    meta = _parameters(design)
    with np.load(path.parent / "design.npz", allow_pickle=False) as saved:
        _check_fields(saved, meta)
        meta = _group_metadata(meta, case, saved["training_initial_states"][case],
                               saved["path_plant_seeds"][case], saved["path_input_seeds"][case])
    scorer = MomentErrors(net)
    if path.is_file():
        # Validate the complete fit before reuse, without creating the test bank.
        with np.load(path, allow_pickle=False) as saved:
            return _metrics(design, scorer, saved, meta)
    lengths = meta["steps_per_trajectory"]
    budgets = meta["samples_per_policy"]
    # Scalar shocks and demands share one RNG. Keep the full shock stream
    # before taking a demand prefix so paired paths agree with adaptive training.
    horizon = design.checkpoints[-1] if net.scalar_noise else lengths[-1]
    data = generate_open_loop(system, meta["initial"], meta["path_plant_seeds"],
                              meta["path_input_seeds"], lengths[-1], draw_horizon=horizon)
    costs, oracles = _training_costs(system, data, lengths)
    solver = xing_solver(net, mode=meta["xing_mode"])
    basis = net.reduced_basis if net.box_inputs else None
    matrices, demands, moments, tests = [], [], [], []
    for k, budget in enumerate(budgets):
        fit = fit_xing_mals(data.states, data.input_mean, data.input_raw,
                            budget=budget, ridge=net.ridge, solver=solver)
        if fit.state_noise is not None:
            np.testing.assert_allclose(_full_operator(fit, solver), scorer.operator(fit.raw_moment),
                                       rtol=1e-11, atol=1e-10, equal_nan=False)
        policy = build_xing_controller(net, fit, solver, basis=basis)
        check = case == 0 and k in (0, len(budgets) - 1)
        tests.append(design.test_controller(policy, verify=check))
        matrices.append(fit.state_matrix)
        demands.append(fit.demands)
        moments.append(pack_raw_moment(fit.raw_moment))
    result = dict(meta, individual_training_cost=costs, individual_oracle_training_cost=oracles,
                  test_cost=np.stack(tests), state_matrix=np.stack(matrices),
                  demand_means=np.stack(demands), raw_moment_packed=np.stack(moments))
    summary = _metrics(design, scorer, result, meta)
    save_shard(path, **result)
    return summary


def _reference_regret(design, count):
    """Consult historical results only for an explicitly requested verification."""
    with np.load(design.baseline, allow_pickle=False) as baseline:
        methods = baseline["methods"].tolist()
        position = methods.index("xing_mals_projected")
    with np.load(design.baseline_results, allow_pickle=False) as archive:
        reference = archive["training_regret_per_step"]
    if reference.shape != (design.training_count, count, len(methods)):
        raise ValueError("The archived Xing budgets do not match the requested experiment.")
    return reference[..., position]


def _metrics(design, scorer, result, meta):
    _check_fields(result, meta)
    net = design.net
    budgets = meta["samples_per_policy"]
    count, paths = len(budgets), meta["paths_per_training_initial_state"]
    width = net.moment_count * (net.moment_count + 1) // 2
    shapes = dict(individual_training_cost=(count, paths), individual_oracle_training_cost=(count, paths),
                  test_cost=(count, design.test_count * design.paths_per_start),
                  state_matrix=(count, net.n, net.n), demand_means=(count, len(net.sources)),
                  raw_moment_packed=(count, width))
    fields = {key: result[key] for key in shapes}
    for key, shape in shapes.items():
        if fields[key].shape != shape or not np.isfinite(fields[key]).all():
            raise ValueError(f"Invalid Xing result in {key}.")
    tests = fields["test_cost"]
    costs, oracles = fields["individual_training_cost"], fields["individual_oracle_training_cost"]
    if (np.any(tests <= 0.) or np.any(np.diff(costs, axis=0, prepend=0.) < 0.)
            or np.any(np.diff(oracles, axis=0, prepend=0.) < 0.)):
        raise ArithmeticError("Invalid held-out or cumulative training costs.")
    packed = fields["raw_moment_packed"]
    means = validate_full_moments(net, fields["state_matrix"], fields["demand_means"], packed, xing=True)
    if net.box_inputs:
        first = scorer.first_error(means)
        second = [scorer.operator_error(scorer.operator(unpack_raw_moment(p, net.moment_count)))
                  for p in packed]
    else:
        first, second = scorer.relative_errors(means, packed)
    regret = (costs - oracles).sum(axis=1) / budgets
    metrics = np.column_stack((first, second, regret, tests.mean(axis=1) / design.test_steps))
    return metrics, oracles.sum(axis=1)


def run_xing_experiment(design, jobs):
    """Fit one policy per training start, pooling its N time-aligned trajectories."""
    if jobs < 1:
        raise ValueError("Specify a positive worker count.")
    meta = _parameters(design)
    budgets = meta["samples_per_policy"]
    _prepare(design, meta)
    reference = _reference_regret(design, len(budgets)) if design.verify else None
    worker = partial(_fit_group, design.root, design.verify, design.signature)
    results, oracles = zip(*design.run_cases(worker, jobs))
    if reference is not None:
        np.testing.assert_allclose(np.asarray(results)[..., 2], reference, atol=1e-8, rtol=1e-11,
                                   equal_nan=False, err_msg="Xing training regret")
    mode = meta["xing_mode"]
    output = design.xing_results(mode)
    design.save_groups(output, mode, budgets, meta["steps_per_trajectory"], results, oracles)
    return output


def main_xing(entry, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=os.getenv("XING_JOBS") or None,
                        help="Number of parallel training starts.")
    parser.add_argument("--verify", action="store_true", help="Check the archived oracle and Xing regret.")
    args = parser.parse_args(argv)
    design = experiment_for(entry, verify=args.verify)
    jobs = design.settings.xing_jobs if args.jobs is None else args.jobs
    output = run_xing_experiment(design, jobs)
    print(f"Xing MALS ({design.settings.xing_mode}) results saved in {output}", flush=True)
    return output
