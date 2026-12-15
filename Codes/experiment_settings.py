"""Experiment budgets and reproducible random streams, independent of graph topology."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

TRAIN_INITIAL_SEED = 2026121001
TEST_INITIAL_SEED = 2026121700
TRAIN_PATH_SEED = 2026121101
TEST_PATH_SEED = 202612170000
DESIGN_SEED = 2026121600


def _count(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer.")
    return value


def _steps(values, label):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{label} must be a nonempty list of transition counts.")
    steps = tuple(_count(v, label) for v in values)
    if tuple(sorted(set(steps))) != steps:
        raise ValueError(f"{label} must be strictly increasing.")
    return steps


def read_settings(root):
    """All fields are optional. Absence of experiment.json selects a portable design."""
    path = Path(root) / "experiment.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    known = {"name", "training_count", "test_count", "paths_per_start", "test_steps",
             "checkpoints", "budgets", "xing_trajectories", "mode", "jobs"}
    unknown = raw.keys() - known
    if unknown:
        raise ValueError(f"Unknown experiment settings in {path}: {sorted(unknown)}")
    return raw


def dense_mode(moment_count, mode=None):
    """Use dense algebra for small systems. Bound one dense raw-moment Gram to 32 MiB."""
    if mode is None:
        width = moment_count * (moment_count + 1) // 2
        return width * width * 8 <= 32 * 1024**2
    if mode not in ("dense", "sparse"):
        raise ValueError("Omit mode for automatic selection or use dense or sparse.")
    return mode == "dense"


@dataclass(frozen=True)
class ExperimentSettings:
    name: str
    training_count: int
    test_count: int
    paths_per_start: int
    test_steps: int
    checkpoints: tuple[int, ...]
    budgets: tuple[int, ...]
    xing_trajectories: int
    mode: str
    jobs: int
    refit_every = 1
    segment_steps = 5000

    @property
    def xing_budgets(self):
        return self.budgets

    @property
    def xing_mode(self):
        return self.mode

    @property
    def xing_jobs(self):
        return self.jobs if self.mode == "dense" else min(2, self.jobs)

    @classmethod
    def resolve(cls, raw, net):
        name = raw.get("name", "network")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("name must be a simple identifier without a directory path.")
        if "mode" in raw and raw["mode"] not in ("dense", "sparse"):
            raise ValueError("mode must be dense or sparse when present.")
        checkpoints = _steps(raw.get("checkpoints", tuple(range(500, 5001, 500))), "checkpoints")
        budgets = _steps(raw.get("budgets", checkpoints), "budgets")
        if not set(budgets) <= set(checkpoints) or budgets[-1] != checkpoints[-1]:
            raise ValueError("budgets must select checkpoints including the final one.")
        paths = _count(raw.get("xing_trajectories", 1), "xing_trajectories")
        if any(t % paths for t in budgets):
            raise ValueError("Each comparison budget must divide evenly among Xing trajectories.")

        def count(key, default):
            return _count(raw.get(key, default), key)

        return cls(name, count("training_count", 50), count("test_count", 50),
                   count("paths_per_start", 10), count("test_steps", 50),
                   checkpoints, budgets, paths, "dense" if net.use_dense else "sparse",
                   count("jobs", 1))
