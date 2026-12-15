"""Plot the four identification settings from a common-trajectory summary."""

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np

from plot_comparison import INK, PANEL_STYLE, budget_ticks, read_summary, save_pdf


GROUPS = {
    "i": ("(i) Conservation + structure", "#487AB2", "#2A5586"),
    "ii": ("(ii) Conservation only", "#C35757", "#8E3537"),
    "iii": ("(iii) Structure only", "#E7BF45", "#A07B1E"),
    "iv": ("(iv) Neither", "#A2ABB4", "#65717C"),
}
MOMENTS = (
    ("first_moment_error_pct", "First-moment error (%)"),
    ("second_moment_error_pct", "Second-moment error (%)"),
)


def plot_ablation(csv_path, pdf_path, *, steps, panel_scales=None, count=None, signature=None):
    """Compare the moment errors of the four identification groups at each prefix."""
    values = read_summary(csv_path, steps, GROUPS, MOMENTS,
                          key_column="group", count_column="trajectories", count=count, signature=signature)
    if panel_scales is None:
        panel_scales = [None] * len(MOMENTS)
    positions = np.arange(len(steps))
    spacing = 0.205

    with rc_context(PANEL_STYLE):
        fig = Figure(figsize=(9.8, 4.65))
        axes = fig.subplots(2, 1, sharex=True)
        fig.subplots_adjust(left=0.074, right=0.979, top=0.838, bottom=0.167, hspace=0.57)
        handles = [Patch(facecolor=face, edgecolor=edge, linewidth=0.7, label=label)
                   for label, face, edge in GROUPS.values()]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.074, 0.997),
                   ncol=4, frameon=False, borderaxespad=0, borderpad=0,
                   columnspacing=1.65, handlelength=1.25, handletextpad=0.42, fontsize=11.5)

        for i, (ax, (moment, title), scale) in enumerate(
                zip(axes, MOMENTS, panel_scales, strict=True)):
            lower, upper, ticks = (0., None, None) if scale is None else scale
            for j, (group, (_, face, edge)) in enumerate(GROUPS.items()):
                mean, se = values[:, j, i, :].T
                if (not np.isfinite(values[:, j, i, :]).all() or (se < 0).any()
                        or (scale is not None and ((mean - se).min() < lower or (mean + se).max() > upper))):
                    raise ValueError(f"Invalid or clipped error bar for {csv_path}, {group}, {moment}")
                ax.bar(positions + (j - 1.5) * spacing, mean - lower, bottom=lower,
                       width=0.186, yerr=se,
                       facecolor=face, edgecolor=edge, linewidth=0.58, zorder=3,
                       error_kw={"ecolor": INK, "elinewidth": 0.75, "capthick": 0.75,
                                 "capsize": 1.9, "zorder": 4})
            ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=6)
            ax.set_xlim(-0.54, len(steps) - 0.46)
            if scale is not None:
                ax.set_yticks(ticks)
                ax.set_ylim(lower, upper)
            ax.grid(axis="y", linewidth=0.65, color="#DCE2E6")
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_linewidth(0.65)
            ax.tick_params(axis="both", width=0.65, length=3.0, pad=4.5, labelsize=10.6)
        budget_ticks(axes[-1], steps)
        axes[-1].set_xlabel("Training steps per trajectory", labelpad=8, fontsize=12)
        return save_pdf(fig, pdf_path)
