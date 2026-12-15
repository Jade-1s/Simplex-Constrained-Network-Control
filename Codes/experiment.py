"""Run a numerical experiment from a network directory containing network/model.json."""

import argparse
import json
import os
from pathlib import Path
import sys


STAGES = ("check", "assumptions", "mean", "joint", "xing", "ablation", "plot", "all")


def run(entry, stage, argv=None):
    """Dispatch a network-local driver or a command without importing unrelated solvers."""
    root = Path(entry).resolve()
    if root.is_file():
        root = root.parent
    if (root / "model.json").is_file() and root.name == "network":
        root = root.parent
    if not (root / "network" / "model.json").is_file():
        raise FileNotFoundError(f"Expected {root / 'network' / 'model.json'}")
    args = list(sys.argv[1:] if argv is None else argv)
    if stage == "check":
        argparse.ArgumentParser(description="Validate network and experiment data.").parse_args(args)
        from experiment_design import experiment_for
        design = experiment_for(root)
        net = design.net
        info = dict(states=net.n, source_sizes=net.sizes, control_width=net.plan_width,
                    observable_input_width=net.observable_input_basis.shape[1],
                    coefficients=net.moment_count, internal_columns=len(net.columns),
                    mode=design.settings.mode, checkpoints=design.checkpoints,
                    budgets=design.ablation_steps, xing_trajectories=design.settings.xing_trajectories,
                    block_length=net.block_length, ridge=net.ridge)
        print(json.dumps(info, indent=2))
        return info
    if stage == "assumptions":
        from assumption_verification import main_verification
        return main_verification(root, args)
    if stage in ("mean", "joint"):
        from mpc_training import main_mpc
        return main_mpc(root, "mean_only" if stage == "mean" else "joint_moment", args)
    if stage == "xing":
        from xing_experiment import main_xing
        return main_xing(root, args)
    if stage == "ablation":
        from ablation import main_ablation
        return main_ablation(root, args)
    if stage == "plot":
        from plot_comparison import main_plot
        return main_plot(root, args)
    if stage != "all":
        raise ValueError(f"Unknown experiment stage {stage!r}.")
    parser = argparse.ArgumentParser(description="Run all six stages and render both PDFs.")
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--verify", action="store_true", help="Require matching reference archives.")
    options = parser.parse_args(args)
    if options.jobs is not None and options.jobs < 1:
        parser.error("--jobs must be positive.")
    verify = ["--verify"] if options.verify else []
    workers = [] if options.jobs is None else ["--jobs", str(options.jobs)]
    run(root, "assumptions", [])
    for method in ("mean", "joint", "xing"):
        run(root, method, workers + verify)
    run(root, "plot", ["comparison", "--source", "run", *verify])
    return run(root, "ablation", workers + verify)  # Also renders the ablation PDF.


def launch(entry, stage, argv=None):
    """Set worker thread limits before importing NumPy, SciPy or a plotting backend."""
    for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    return run(entry, stage, argv)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", type=Path, help="Directory containing network/model.json")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="Arguments of the selected stage")
    args = parser.parse_args(argv)
    launch(args.network, args.stage, args.options)


if __name__ == "__main__":
    main()
