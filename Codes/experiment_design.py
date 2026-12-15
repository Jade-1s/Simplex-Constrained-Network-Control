"""Paired starts, random streams, test paths and result conventions for the numerical experiments."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from functools import lru_cache, cached_property
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from proposed_moment_identification import MEAN_SOLVER_ID
from model import NetworkConfig, NetworkSimulation, network_root
from moment_evaluation import MomentErrors, ablation_reference
from stochastic_mpc import Controller
from experiment_settings import (DESIGN_SEED, TRAIN_INITIAL_SEED, TEST_INITIAL_SEED,
                                 TRAIN_PATH_SEED, TEST_PATH_SEED, ExperimentSettings,
                                 read_settings)
from experiment_results import (
    METRIC_VERSION, MPC_METHODS, fit_file, save_groups, save_shard, training_system_signature,
)


def experiment_for(entry, *, verify=False):
    """Reuse paired banks within each worker, invalidating edits to either JSON file."""
    root = network_root(entry)
    model = root / "network" / "model.json"
    settings = json.dumps(read_settings(root), sort_keys=True, allow_nan=False)
    return _experiment(root, sha256(model.read_bytes()).digest(), settings, verify)


@lru_cache(maxsize=4)
def _experiment(root, revision, settings_json, verify):
    raw = json.loads(settings_json)
    net = NetworkConfig(root / "network" / "model.json", mode=raw.get("mode"))
    return ExperimentDesign(root, net, ExperimentSettings.resolve(raw, net), verify=verify)


class ExperimentDesign:
    """One network, a common experimental protocol and a separate optional reference."""

    def __init__(self, root, net, settings=None, *, verify=False):
        self.root, self.net, self.verify = Path(root), net, verify
        if settings is None:
            raw = read_settings(root)
            if raw.get("mode") is not None and (raw["mode"] == "dense") != net.use_dense:
                raise ValueError("Network mode conflicts with experiment.json. Use experiment_for(root).")
            settings = ExperimentSettings.resolve(raw, net)
        self.settings = cfg = settings
        self.training_count, self.test_count = cfg.training_count, cfg.test_count
        self.paths_per_start, self.test_steps = cfg.paths_per_start, cfg.test_steps
        self.checkpoints, self.ablation_steps = cfg.checkpoints, cfg.budgets
        protocol = asdict(cfg)
        # Worker counts and display identifiers do not affect any random stream.
        protocol.pop("jobs")
        protocol.pop("name")
        protocol.update(seeds=[TRAIN_INITIAL_SEED, TEST_INITIAL_SEED, TRAIN_PATH_SEED,
                               TEST_PATH_SEED, DESIGN_SEED], refit_every=cfg.refit_every,
                        segment_steps=cfg.segment_steps)
        self.experiment_key = json.dumps(protocol, sort_keys=True)
        stem = f"{cfg.name}_{self.training_count}train_{self.test_count}test"
        self.baseline = self.root / "network" / f"{stem}.npz"
        self.baseline_results = self.root / "results" / f"{stem}_results.npz"
        self.system = NetworkSimulation(net)

    @cached_property
    def work(self):
        # Different numerical/configuration revisions can coexist without stale checkpoints.
        return self.root / "results" / "runs" / self.signature[:16]

    @property
    def ablation_root(self):
        return self.work / "ablation"

    def ablation_file(self, case, step, mode):
        if step not in self.ablation_steps or not 0 <= case < self.training_count:
            raise ValueError("Unknown ablation case or budget.")
        return self.ablation_root / "fits" / mode.paper_group / f"case-{case+1:02d}-{step:05d}.npz"

    @cached_property
    def ablation_scorer(self):
        """Check that every ablation budget refers to the paired joint-MPC design."""
        self.validate_design()
        return MomentErrors(self.net)

    @cached_property
    def ablation_truth(self):
        """Use the same oracle and cross-check the factor and operator norms."""
        scorer = self.ablation_scorer
        reference = ablation_reference(self.net)
        if not self.net.box_inputs:
            np.testing.assert_allclose(reference[2:], (scorer.first_norm**2, scorer.second_norm_sq),
                                       rtol=1.e-12)
        return reference

    def method_dir(self, method):
        if method not in MPC_METHODS:
            raise ValueError(f"Unknown adaptive policy {method}")
        return self.work / method

    def case_file(self, method, case):
        return self.method_dir(method) / f"case-{case + 1:02d}.npz"

    def xing_results(self, mode):
        if mode not in ("dense", "sparse"):
            raise ValueError("Xing mode must be dense or sparse.")
        return self.work / "xing_mals" / mode

    def _starts(self, seed, count):
        rng = np.random.Generator(np.random.PCG64(seed))
        return rng.uniform(0., 10., (count, self.net.n))

    def training_starts(self):
        return self._starts(TRAIN_INITIAL_SEED, self.training_count)

    def training_design(self):
        runs = np.arange(self.training_count, dtype=np.int64)
        first_input = max(DESIGN_SEED + 1, TRAIN_PATH_SEED + self.training_count)
        return self.training_starts(), TRAIN_PATH_SEED + runs, first_input + runs

    def testing_starts(self):
        return self._starts(TEST_INITIAL_SEED, self.test_count)

    def testing_seeds(self):
        return (TEST_PATH_SEED + max(50, self.paths_per_start) * np.arange(self.test_count)[:, None]
                + np.arange(self.paths_per_start))

    @cached_property
    def signature(self):
        oracle = self.system.controller(self.system.oracle_fit, True, previous_mode=0)
        return training_system_signature(self.system, oracle, self.experiment_key)

    def case_metadata(self, case):
        starts, seeds, input_seeds = self.training_design()
        return dict(mean_solver_id=MEAN_SOLVER_ID, system_signature=self.signature,
                    case=case + 1, checkpoints=self.checkpoints, seed=seeds[case],
                    input_seed=input_seeds[case], initial=starts[case], link_units=self.net.units,
                    ridge=self.net.ridge, block_length=self.net.block_length, test_steps=self.test_steps)

    @cached_property
    def test_bank(self):
        """Cache one set of common paths per worker. Preserve the original draw order."""
        starts = np.repeat(self.testing_starts(), self.paths_per_start, axis=0)
        seeds = self.testing_seeds()
        # The scalar law consumes all shocks before the first source demand. Preserve
        # the training-length prefix used for held-out paths in the paper.
        horizon = max(self.checkpoints[-1], self.test_steps) if self.net.scalar_noise else self.test_steps
        paths = (tuple(field[:self.test_steps].copy() for field in self.system.draws(int(seed), horizon))
                 for seed in seeds.flat)
        return (starts, *(np.stack(field) for field in zip(*paths)))

    def setup(self):
        """Return the system and cached held-out paths for programmatic use."""
        return self.system, self.test_bank

    def test_controller(self, policy, verify=False):
        """Evaluate a frozen controller, optionally checking a subset path by path."""
        if verify:
            starts, *draws = self.test_bank
            subset = (starts[::13], *(field[::13, :20] for field in draws))
            scalar = []
            for i in range(len(subset[0])):
                path = tuple(field[i:i + 1] for field in subset)
                scalar.append(self.system.rollout(Controller(self.net, policy.cost), path)[0])
            batched = self.system.rollout(policy, subset)
            np.testing.assert_allclose(batched, scalar, atol=1e-8, rtol=1e-9)
        return self.system.rollout(policy, self.test_bank)

    def _design_fields(self):
        """Metadata shared by fresh computation, resumption and read-only verification."""
        starts, seeds, _ = self.training_design()
        net, system = self.net, self.system
        fields = dict(mean_solver_id=MEAN_SOLVER_ID, system_signature=self.signature,
                      q=system.q, r=system.r, horizon=net.horizon, checkpoints=self.checkpoints,
                      block_length=net.block_length, training_initial_states=starts, training_seeds=seeds,
                      test_steps=self.test_steps, mean_ridge=net.ridge, joint_ridge=net.ridge,
                      mean_conserve_flow=True, joint_conserve_flow=True,
                      test_initial_states=self.testing_starts(), test_seeds=self.testing_seeds())
        if not net.box_inputs:
            fields.update(observed_modes=False, oracle_modes=system.oracle_fit.modes,
                          oracle_demand_means=system.oracle_fit.demand_means,
                          oracle_raw_moment=system.oracle_fit.raw_moment)
        fields.update(metric_version=METRIC_VERSION, numerical_mode=self.settings.mode,
                      training_count=self.training_count, test_count=self.test_count,
                      paths_per_start=self.paths_per_start, budgets=self.ablation_steps,
                      xing_trajectories=self.settings.xing_trajectories,
                      experiment_settings=self.experiment_key, model_digest=net.model_digest)
        return fields

    def _check_costs(self, fields, costs):
        if (costs.shape != (self.test_count, self.paths_per_start)
                or not np.all(np.isfinite(costs) & (costs > 0))):
            raise ValueError("Invalid paired oracle costs.")
        if not self.verify:
            return
        with np.load(self.baseline, allow_pickle=False) as baseline:
            for key in ("training_initial_states", "test_initial_states", "test_seeds", "test_steps"):
                np.testing.assert_array_equal(fields[key], baseline[key], err_msg=key)
        with np.load(self.baseline_results, allow_pickle=False) as archived:
            np.testing.assert_allclose(costs, archived["oracle_costs"], rtol=1e-11, atol=1e-7,
                                       equal_nan=False, err_msg="Paired oracle costs")

    def validate_design(self):
        """Read a complete paired design without creating or repairing any results."""
        fields = self._design_fields()
        with np.load(self.work / "design.npz", allow_pickle=False) as saved:
            for key, value in fields.items():
                np.testing.assert_array_equal(saved[key], value, err_msg=key)
            costs = saved["primary_oracle_cost"]
        self._check_costs(fields, costs)
        return costs

    def prepare(self):
        """Prepare from model data alone. Only --verify needs external reference archives."""
        if self.verify:
            for archive in (self.baseline, self.baseline_results):
                if not archive.is_file():
                    raise FileNotFoundError(f"Verification requires {archive}. Omit --verify for a fresh run.")
        dest = self.work / "design.npz"
        if dest.is_file():
            self.validate_design()
        else:
            fields = self._design_fields()
            policy = self.system.controller(self.system.oracle_fit, True, previous_mode=0)
            costs = self.test_controller(policy).reshape(self.test_count, self.paths_per_start)
            self._check_costs(fields, costs)
            save_shard(dest, **fields, primary_oracle_cost=costs)
        return self.signature

    def run_cases(self, worker, jobs, *, first=1, last=None):
        """Pass zero-based case indices to a top-level worker. CLI case numbers start at 1."""
        last = self.training_count if last is None else last
        if not 1 <= first <= last <= self.training_count or jobs < 1:
            raise ValueError(f"Expected 1 <= first <= last <= {self.training_count} and jobs >= 1.")
        cases = range(first - 1, last)
        results = [None] * len(cases)
        if jobs == 1:
            for case in cases:
                results[case - cases.start] = worker(case)
                print(f"Completed case {case + 1}", flush=True)
            return results
        with ProcessPoolExecutor(max_workers=min(jobs, len(cases)), mp_context=get_context("spawn")) as pool:
            tasks = {pool.submit(worker, case): case for case in cases}
            for task in as_completed(tasks):
                results[tasks[task] - cases.start] = task.result()
                print(f"Completed case {tasks[task] + 1}", flush=True)

        return results

    def save_groups(self, output, method, budgets, lengths, values, oracle_costs):
        return save_groups(self, output, method, budgets, lengths, values, oracle_costs)
