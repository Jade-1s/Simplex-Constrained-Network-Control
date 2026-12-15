"""Small deterministic consistency tests. No paper data or experiment runs required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from covariance_subspace import DenseMomentStatistics
from experiment_design import experiment_for
from model import NetworkConfig
from moment_coordinates import normalized_observations, pack_raw_moment, unpack_raw_moment
from moment_evaluation import MomentErrors, observable_errors
from proposed_moment_identification import IdentificationMode, make_estimator
from stochastic_mpc import build_controller, build_oracle_data
from moment_coordinates import ReducedMomentFit
from xing_mals import input_schedule, replicate_seeds


def three_route_model():
    """A single source splits flow among three two-link routes."""
    transition = np.diag([.6, .5, .4, .3, .4, .5])
    transition[3:, :3] = np.diag([.4, .5, .6])
    shock = np.zeros_like(transition)
    shock[:3, :3] = -np.eye(3)
    shock[3:, :3] = np.eye(3)
    return {
        "G": {"E": [[1, 2], [1, 3], [1, 4], [2, 5], [3, 5], [4, 5]]},
        "V_src": [1], "V_out": [5],
        "A^star": transition.tolist(), "b^star": [2.],
        "delta_A": {"distribution": "discrete", "values": [-.05, .05],
                    "probabilities": [.5, .5], "D": shock.tolist()},
        "delta_B": {"distribution": "uniform", "independent_uniform_draws": True,
                    "lower": [-.25], "upper": [.25]},
        "Q": [1, 2, 3, 2, 1, 1], "P_f": [1, 2, 3, 2, 1, 1], "R": [.1] * 3,
        "N_h": 3, "N_blklen": 7, "lambda": .001,
    }


def binary_model(count):
    """Direct outlet links with no internal conservation columns."""
    n = 2 * count
    return {
        "G": {"E": [[i + 1, count + 1] for i in range(count) for _ in range(2)]},
        "V_src": list(range(1, count + 1)), "V_out": [count + 1],
        "A^star": np.diag(np.linspace(.2, .7, n)).tolist(), "b^star": [2.] * count,
        "delta_A": {"distribution": "discrete", "values": [-.1, .1],
                    "probabilities": [.5, .5], "D": np.eye(n).tolist()},
        "delta_B": {"distribution": "uniform", "independent_uniform_draws": True,
                    "lower": [-.1] * count, "upper": [.1] * count},
        "Q": [1.] * n, "P_f": [1.] * n, "R": [.1] * n,
        "N_h": 2, "N_blklen": 3, "lambda": .001,
    }


class NetworkTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "network" / "model.json"
        self.path.parent.mkdir()
        self.path.write_text(json.dumps(three_route_model()), encoding="utf-8")
        self.settings = self.root / "experiment.json"

    def load(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")
        return NetworkConfig(self.path)

    def test_dimensions_independent_of_experiment(self):
        self.settings.write_text(json.dumps(dict(checkpoints=[2, 6, 10], budgets=[2, 10],
                                                 training_count=3, test_count=1, paths_per_start=1,
                                                 xing_trajectories=2)))
        d = experiment_for(self.root)
        self.assertEqual(d.net.sizes, (3,))
        self.assertTrue(d.net.scalar_noise)
        self.assertFalse(d.net.box_inputs)
        self.assertEqual(d.net.columns.tolist(), [0, 1, 2])
        self.assertEqual(d.testing_seeds().shape, (1, 1))
        self.assertEqual(d.ablation_steps, (2, 10))
        self.assertEqual(replicate_seeds(d.training_design()[1], 2).shape, (3, 2))
        self.assertFalse((self.root / "results").exists())
        key = d.signature
        for field in ("N_blklen", "lambda"):
            model = three_route_model()
            model[field] *= 2
            self.load(model)
            self.assertNotEqual(experiment_for(self.root).signature, key)
        self.settings.write_text('{"checkpoints":[5],"xing_trajectories":2}')
        with self.assertRaises(ValueError):
            experiment_for(self.root)

    def test_varying_binary_source_counts(self):
        for count in (1, 2, 3):
            with self.subTest(count=count):
                net = self.load(binary_model(count))
                basis = net.observable_input_basis
                np.testing.assert_allclose(basis.T @ basis, np.eye(count+1), atol=1.e-13)
                np.testing.assert_allclose(net.input_projector @ basis, basis, atol=1.e-13)
                schedule = input_schedule(net)
                np.testing.assert_allclose(schedule.mean[:, 0], np.sqrt(count / 2.))
                np.testing.assert_allclose(net.observable_mean_weight[net.n:], count / (count+1))
                truth = ReducedMomentFit(net.true_mean, net.reduced_basis, net.true_raw_moment)
                np.testing.assert_allclose(build_controller(net, truth).cost,
                                           build_oracle_data(net), atol=1.e-11)
                self.assertEqual(len(net.columns), 0)

    def test_simplex_and_conditional_draws(self):
        d = experiment_for(self.root)
        net = d.net
        state = np.ones(net.n)
        policy = d.system.controller(net.oracle_moments)
        # Nonnegative, but not feasible for a simplex warm start.
        plan = policy.plan(state, initial=np.ones((net.horizon, net.plan_width)))
        np.testing.assert_allclose(plan.sum(axis=1), 1., atol=1.e-9)
        self.assertGreaterEqual(plan.min(), 0.)
        data = binary_model(1)
        data["delta_A"] = dict(distribution="conditional_discrete", values=[0, 1],
                               probabilities=[.5, .5], A_k=[],
                               eta=dict(independent_given_k=True, zero_at_k=0,
                                        groups=[dict(distribution="discrete", J=[1, 2],
                                                     values=[-.1, .1], probabilities=[.5, .5])]))
        net = self.load(data)
        self.assertFalse(net.scalar_noise)
        modes, index, _ = net.draw_disturbances(3, 12, 1234)
        factors = net.column_factors[np.arange(net.n), index]
        np.testing.assert_allclose(factors[modes == 0], 1.)
        self.assertTrue(np.isin(factors[modes == 1], [.9, 1.1]).all())

    def test_structured_statistics_and_packing(self):
        for mode in ("dense", "sparse"):
            net = NetworkConfig(self.path, mode=mode)
            rng = np.random.default_rng(97)
            x = rng.random((13, net.n))
            u = rng.dirichlet(np.ones(3), size=12)
            a = make_estimator(net, IdentificationMode.JOINT_BOTH)
            b = make_estimator(net, IdentificationMode.JOINT_BOTH)
            for t in range(len(u)):
                a.observe(x[t], u[t], x[t+1])
            b.observe_segment(x, u)
            for lhs, rhs in zip(a.statistics.quadratics(), b.statistics.quadratics(), strict=True):
                if hasattr(lhs, "toarray"):
                    lhs, rhs = lhs.toarray(), rhs.toarray()
                np.testing.assert_allclose(lhs, rhs, atol=1.e-12)
            f, y = normalized_observations(net, x[:-1], u, x[1:])
            incremental = DenseMomentStatistics(f, y, net.ridge, stop=4)
            incremental.extend(len(f))
            fresh = DenseMomentStatistics(f, y, net.ridge)
            for field in ("gram", "rhs", "target_norm"):
                np.testing.assert_allclose(getattr(fresh, field), getattr(incremental, field), atol=1.e-12)
            k = rng.normal(size=(2, net.n, f.shape[1]))
            dense = fresh.gradient(k)[1]
            blocked = incremental.gradient(k, blocked=True)[1]
            v = rng.normal(size=(dense.shape[1], 2))
            np.testing.assert_allclose(dense @ v, blocked @ v, atol=1.e-10)
            packed = pack_raw_moment(net.true_raw_moment)
            np.testing.assert_allclose(unpack_raw_moment(packed, net.moment_count), net.true_raw_moment)
            errors = MomentErrors(net).relative_errors(net.true_mean[None], packed[None])
            np.testing.assert_allclose(errors, 0., atol=1.e-10)

    def test_invalid_data_and_errors(self):
        net = NetworkConfig(self.path)
        mean = np.zeros((net.n, net.observable_basis.shape[1]))
        with self.assertRaises(ArithmeticError):
            observable_errors(net, mean, np.ones_like(mean), np.nan, 1.)
        for field, value in (("E_ent", [[1, 1, 3]]), ("S_A", [1]), ("N_blklen", 0),
                             ("P", [[1, 1]]), ("b^star", [.01])):
            model = three_route_model()
            model[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.load(model)


if __name__ == "__main__":
    unittest.main()
