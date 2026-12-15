"""Combine paired experiment results and plot the two MPC comparison panels."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np


PANEL_SIZE = (9.3, 3.95)
METHOD_STYLES = {
    "mean_only": ("Mean-only MPC", "#C35757", "#8E3537"),
    "xing_mals_projected": ("Xing MALS", "#487AB2", "#2A5586"),
    "joint_moment": ("Joint-moment MPC", "#E7BF45", "#A07B1E"),
}
INK = "#28323A"
PANEL_STYLE = {
    "font.family": "STIXGeneral",
    "font.size": 11,
    "mathtext.fontset": "stix",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#7B848C",
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "text.usetex": False,
    "savefig.facecolor": "#FFFFFF",
}


def budget_ticks(ax, steps):
    """Keep the first and last budget visible even on long runs."""
    labels = [f"{step:,}" for step in steps]
    max_ticks = max(2, 60 // max(map(len, labels)))
    ticks = np.linspace(0, len(steps) - 1, min(len(steps), max_ticks), dtype=int)
    ax.set_xticks(ticks, [labels[i] for i in ticks])


def draw_panel(figure, steps, methods, means, errors, ylabel, scale=None, *, xlabel="Training steps"):
    """Draw paired bars with one standard error on a Figure or SubFigure."""
    shape = (len(steps), len(methods))
    if (means.shape != shape or errors.shape != shape or not np.isfinite(means).all()
            or not np.isfinite(errors).all() or (errors < 0).any()):
        raise ValueError("Expected a finite mean and standard error for every bar.")

    ax = figure.subplots()
    figure.subplots_adjust(left=0.11, right=0.988, bottom=0.165, top=0.82)
    positions = np.arange(len(steps))
    width = 0.222
    for k, method in enumerate(methods):
        label, color, edge = METHOD_STYLES[method]
        offset = (k - (len(methods) - 1) / 2) * (width + 0.022)
        bars = ax.bar(positions + offset, means[:, k], width=width, color=color,
                      edgecolor=edge, linewidth=0.6, label=label, yerr=errors[:, k],
                      error_kw={"ecolor": INK, "elinewidth": 0.58, "capsize": 1.65,
                                "capthick": 0.58, "zorder": 4}, zorder=3)
        np.testing.assert_allclose([bar.get_height() for bar in bars], means[:, k])
        segments = bars.errorbar.lines[2][0].get_segments()
        np.testing.assert_allclose(np.asarray(segments)[:, :, 1],
                                   np.column_stack((means[:, k] - errors[:, k],
                                                    means[:, k] + errors[:, k])))

    budget_ticks(ax, steps)
    ax.set_xlim(-0.53, positions[-1] + 0.53)
    ax.set_xlabel(xlabel, fontsize=12, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=8)
    # Leave Matplotlib's full data limits in place for new costs and negative gaps.
    if scale is not None:
        upper, interval = scale
        if (means - errors).min() < 0 or (means + errors).max() > upper:
            raise ValueError("The paper axis would clip an error bar.")
        ax.set_ylim(0., upper)
        ax.yaxis.set_major_locator(MultipleLocator(interval))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDE3E8", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=3.5, pad=5)
    figure.legend(*ax.get_legend_handles_labels(), loc="upper center",
                  bbox_to_anchor=(0.55, 0.97), ncol=len(methods), frameon=False,
                  handlelength=1.25, columnspacing=2.1, fontsize=12)


COMPARISON_PANELS = (
    ("training_regret_per_step", "Regret per step during training"),
    ("oracle_gap_pct", "Oracle MPC gap during testing (%)"),
)


def summarize_comparison(design, output, paths, oracle):
    """Pair all policies by starting state and budget using the validated test design."""
    from experiment_design import METRIC_VERSION
    from moment_evaluation import FIRST_MOMENT_METRIC

    settings = design.settings
    steps, count = settings.xing_budgets, design.training_count
    oracle_per_step = np.mean(oracle) / design.test_steps
    if not np.isfinite(oracle_per_step) or oracle_per_step <= 0:
        raise ValueError("An oracle gap requires positive, finite mean test cost.")
    if not set(steps).issubset(design.checkpoints):
        raise ValueError("Comparison budgets must also be MPC checkpoints.")
    metrics = ("first_moment_error_pct", "second_moment_error_pct",
               "training_regret_per_step", "test_cost_per_step", "oracle_gap_pct")
    summary, training_oracles = {}, {}
    for method, path in paths.items():
        xing = method == "xing_mals_projected"
        identity, expected = ("xing_mode", settings.xing_mode) if xing else ("method", method)
        trajectories = settings.xing_trajectories if xing else 1
        fields = [name for name in metrics[:-1]
                  if method != "mean_only" or name != "second_moment_error_pct"]
        groups = {step: {} for step in (steps if xing else design.checkpoints)}
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if (row.get("first_moment_metric") != FIRST_MOMENT_METRIC
                        or row.get("metric_version") != METRIC_VERSION
                        or row.get("system_signature") != design.signature
                        or int(row["block_length"]) != design.net.block_length
                        or float(row["ridge"]) != design.net.ridge):
                    raise ValueError(f"Different design or metrics in {path}. Regenerate its summary.")
                group, step = int(row["group"]), int(row["samples_per_policy"])
                if (row[identity] != expected
                        or step not in groups or int(row["steps_per_trajectory"]) * trajectories != step
                        or not 1 <= group <= count or group != int(row["training_initial_state_id"])
                        or group in groups[step]):
                    raise ValueError(f"Unpaired or duplicate group {group} at {step} in {path}")
                second = row["second_moment_error_pct"]
                if (method == "mean_only") != (second == ""):
                    raise ValueError(f"Unexpected second-moment field for {method}")
                groups[step][group] = row
        for step, records in groups.items():
            if len(records) != count:
                raise ValueError(f"Missing training groups at {step} in {path}")
            samples = {name: np.array([records[i][name] for i in range(1, count + 1)], dtype=float)
                       for name in (*fields, "oracle_training_cost")}
            costs, paired = samples["test_cost_per_step"], samples["oracle_training_cost"]
            if (not all(np.isfinite(col).all() for col in samples.values())
                    or (costs <= 0).any() or (paired <= 0).any()):
                raise ValueError(f"Invalid metrics at {step} in {path}")
            # A multi-trajectory policy sums shorter paths with different disturbances.
            if trajectories == 1:
                reference = training_oracles.setdefault(step, paired)
                np.testing.assert_allclose(paired, reference, rtol=1e-12, atol=1e-7,
                                           err_msg=f"Oracle mismatch at {step} in {path}")
            if step in steps:
                samples["oracle_gap_pct"] = 100 * (costs / oracle_per_step - 1)
                values = []
                for name in metrics:
                    if name not in samples:
                        values.extend(("", ""))
                    else:
                        column = samples[name]
                        # A single observation gives one bar with no uncertainty estimate.
                        se = column.std(ddof=1) / np.sqrt(count) if count > 1 else 0.
                        values.extend((column.mean(), se))
                summary[step, method] = values

    fields = [f"{metric}_{stat}" for metric in metrics for stat in ("mean", "se")]
    stream = NamedTemporaryFile(dir=output.parent, mode="w", newline="", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(["training_steps", "method", "policies", *fields, "system_signature", "metric_version"])
            for step in steps:
                for method in METHOD_STYLES:
                    writer.writerow([step, method, count, *summary[step, method],
                                     design.signature, METRIC_VERSION])
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def read_summary(csv_path, steps, keys, panels, *, key_column, count_column, count=None, signature=None):
    """Read paired means and standard errors in the requested budget and series order."""
    rows = {}
    fields = [f"{metric}_{stat}" for metric, _ in panels for stat in ("mean", "se")]
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = {"training_steps", key_column, count_column, *fields} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{csv_path} is missing columns {sorted(missing)}")
        for row in reader:
            key = int(row["training_steps"]), row[key_column]
            if signature is not None and row.get("system_signature") != signature:
                raise ValueError(f"Different experiment design in {csv_path}. Recompute the summary.")
            if count is None:
                count = int(row[count_column])
            if key in rows or count < 1 or int(row[count_column]) != count:
                raise ValueError(f"Duplicate row or unexpected sample count for {key} in {csv_path}")
            rows[key] = [float(row[field]) for field in fields]
    expected = {(step, name) for step in steps for name in keys}
    if rows.keys() != expected:
        raise ValueError(f"Missing or unexpected budgets or series in {csv_path}")
    data = np.array([[rows[step, name] for name in keys] for step in steps])
    return data.reshape(len(steps), len(keys), len(panels), 2)


def save_pdf(figure, pdf_path):
    """Write a vector PDF without an interactive window or an external typesetter."""
    output = Path(pdf_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="pdf")
    return output


def plot_comparison(csv_path, pdf_path, *, steps, panel_scales=None, xlabel="Training steps",
                    count=None, signature=None):
    """Compare the three methods at each training budget with one standard error."""
    methods = tuple(METHOD_STYLES)
    values = read_summary(csv_path, steps, methods, COMPARISON_PANELS,
                          key_column="method", count_column="policies", count=count, signature=signature)
    if panel_scales is None:
        panel_scales = [None] * len(COMPARISON_PANELS)
    with rc_context(PANEL_STYLE):
        figure = Figure(figsize=(PANEL_SIZE[0], 2 * PANEL_SIZE[1] + 0.12))
        panels = figure.subfigures(2, 1, hspace=0.025)
        for i, (panel, (_, label), scale) in enumerate(
                zip(panels, COMPARISON_PANELS, panel_scales, strict=True)):
            draw_panel(panel, steps, methods, values[:, :, i, 0], values[:, :, i, 1],
                       label, scale, xlabel=xlabel)
        return save_pdf(figure, pdf_path)


# Only paper figure names and historical axis limits are specific to a publication.
# Every new experiment uses axes derived from its own observations.
_PAPER_FIGURES = {
    "wheatstone": {
        "comparison": ("figure2.pdf", ((700, 100), (30, 5))),
        "ablation": ("table_1a_wheatstone_ablation_bars_panels.pdf",
                     ((2, 25, (2, 5, 10, 15, 20, 25)), (5, 90, (5, 20, 40, 60, 80)))),
    },
    "yangtze": {
        "multiple_paths": True,
        "comparison": ("figure4.pdf", ((21000, 5000), (42, 10))),
        "ablation": ("table_4a_yangtze_ablation_bars_panels.pdf",
                     ((10, 50, (10, 20, 30, 40, 50)), (15, 90, (15, 30, 45, 60, 75, 90)))),
    },
}


def main_plot(entry, argv=None):
    """Render paired comparison and ablation PDFs from one source, without training."""
    from experiment_design import experiment_for
    from plot_ablation import plot_ablation

    plots = {"comparison": plot_comparison, "ablation": plot_ablation}
    parser = argparse.ArgumentParser(description=main_plot.__doc__)
    parser.add_argument("target", nargs="?", default="all", choices=(*plots, "all"))
    parser.add_argument("--source", choices=("note", "run"), help="Paper CSVs or new measurements.")
    parser.add_argument("--verify", action="store_true", help="Check new results against reference data.")
    args = parser.parse_args(argv)
    targets = tuple(plots) if args.target == "all" else (args.target,)
    design = experiment_for(entry, verify=args.verify)
    settings = design.settings
    results = design.root / "results"
    paths = {
        "mean_only": design.method_dir("mean_only") / "groups.csv",
        "joint_moment": design.method_dir("joint_moment") / "groups.csv",
        "xing_mals_projected": design.xing_results(settings.xing_mode) / "groups.csv",
    }
    run_dirs = {"comparison": design.work, "ablation": design.ablation_root / "prefixes"}
    paper = _PAPER_FIGURES.get(settings.name, {})
    source = args.source
    if source is None:
        fresh = ("comparison" in targets and any(path.is_file() for path in paths.values())
                 or any((run_dirs[t] / "comparison.csv").is_file() for t in targets))
        archived = all((results / f"note_{t}.csv").is_file() for t in targets)
        source = "note" if paper and archived and not (fresh or args.verify) else "run"
    if source == "note" and args.verify:
        parser.error("--verify checks new runs. The paper CSVs contain only summary statistics.")

    if source == "run":
        required = list(paths.values()) if "comparison" in targets else []
        if "ablation" in targets:
            required.append(run_dirs["ablation"] / "comparison.csv")
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            parser.error("Missing experiment measurements in " + ", ".join(missing))
        oracle = design.validate_design()
        if "comparison" in targets:
            summarize_comparison(design, design.work / "comparison.csv", paths, oracle)

    outputs = []
    for target in targets:
        name, scales = paper.get(target, (f"{target}.pdf", None))
        if source == "note":
            csv_path = results / f"note_{target}.csv"
            if not csv_path.is_file():
                parser.error(f"Missing paper summary {csv_path}.")
            # An archive keeps its own budgets even after a change to the run settings.
            with csv_path.open(newline="", encoding="utf-8-sig") as archived:
                steps = sorted({int(row["training_steps"]) for row in csv.DictReader(archived)})
            if not steps:
                parser.error(f"No paper data in {csv_path}.")
            pdf_dir = results / "note"
            options = dict(steps=steps, panel_scales=scales)
            multiple_paths = paper.get("multiple_paths", False)
        else:
            csv_path = run_dirs[target] / "comparison.csv"
            pdf_dir = run_dirs[target]
            steps = settings.xing_budgets if target == "comparison" else design.ablation_steps
            options = dict(steps=steps, count=design.training_count, signature=design.signature)
            multiple_paths = settings.xing_trajectories > 1
        if target == "comparison" and multiple_paths:
            options["xlabel"] = "Training transitions per policy"
        path = plots[target](csv_path, pdf_dir / name, **options)
        outputs.append(path)
        print(f"[{source}] {path}")
    return outputs
