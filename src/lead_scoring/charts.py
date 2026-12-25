"""Every chart in charts/. Drawing only: decisions and metrics are computed elsewhere."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

BLUE, ORANGE, LIGHT_BLUE = "#257de0", "#f47230", "#9dc8f7"  # colour-blind-safe pair
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS = {"ok": BLUE, "warning": "#fbb315", "alert": "#dc3c3d"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",  # ships with matplotlib, so output is the same everywhere
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": AXIS,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "figure.dpi": 130,
    }
)


def _save(figure: plt.Figure, directory: Path, name: str, title: str) -> None:
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    figure.tight_layout()
    # Without the version stamp, unchanged data gives byte-identical files.
    figure.savefig(directory / f"{name}.png", metadata={"Software": None})
    plt.close(figure)


def _percent(*axes: object) -> None:
    for axis in axes:
        axis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def _rates(outcome: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Conversion rate per group, with the half-width of its 95% interval."""
    table = outcome.groupby(groups, observed=True).agg(["mean", "size"])
    table["error"] = 1.96 * np.sqrt(table["mean"] * (1 - table["mean"]) / table["size"])
    return table


def weekly_conversion(leads: pd.DataFrame, test_start: pd.Timestamp, directory: Path) -> None:
    day = leads["created_at"].dt.normalize()
    week = day.min() + pd.to_timedelta((day - day.min()).dt.days // 7 * 7, unit="D")
    table = _rates(leads["completed_purchase"], week)
    low, high = table["mean"] - table["error"], table["mean"] + table["error"]
    figure, (rate, volume) = plt.subplots(
        2, 1, figsize=(9, 5.6), sharex=True, height_ratios=[2.2, 1]
    )
    rate.fill_between(table.index, low, high, color=LIGHT_BLUE, alpha=0.45, linewidth=0)
    rate.plot(table.index, table["mean"], color=BLUE, linewidth=2)
    rate.set(ylim=(0, None), title="Conversion rate by week of lead creation, 95% interval")
    _percent(rate.yaxis)
    volume.bar(table.index, table["size"], width=5.5, color=BLUE)
    volume.set_title("Leads per week (the last week is incomplete)")
    volume.grid(axis="x", visible=False)
    for axis in (rate, volume):
        axis.axvline(test_start, color=MUTED, linestyle="--", linewidth=1)
    rate.text(test_start, 0.005, "  held-out test", color=MUTED)
    _save(figure, directory, "01_weekly_conversion", "Leads and conversion over time")


def numeric_distributions(leads: pd.DataFrame, directory: Path) -> None:
    columns = [
        "minutes_since_abandonment",
        "days_to_policy_expiry",
        "price",
        "discount_percent",
        "sessions_last_7d",
        "offer_views_last_7d",
        "price_comparisons_last_7d",
        "days_since_last_visit",
        "expected_margin",
    ]
    figure, axes = plt.subplots(3, 3, figsize=(10, 7.5))
    for axis, column in zip(axes.flat, columns, strict=True):
        values, title = leads[column].dropna(), column.replace("_", " ")
        if column in ("price", "expected_margin"):
            values, title = values / 1e6, f"{title} (millions)"
        discrete = values.nunique() <= 20
        bins = np.arange(values.min() - 0.5, values.max() + 1.5) if discrete else 40
        axis.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
        axis.set_title(title)
        axis.grid(axis="x", visible=False)
    _save(figure, directory, "02_numeric_distributions", "Number of leads by value")


def _groups(values: pd.Series) -> pd.Series:
    """Readable groups: six quantile bins, capped counts, yes/no, or the categories."""
    if values.isin([0, 1]).all():
        return values.map({0: "no", 1: "yes"})
    if not pd.api.types.is_numeric_dtype(values):
        return values
    if values.nunique() <= 20:
        return values.clip(upper=6).map(lambda v: "6+" if v == 6 else f"{v:.0f}")
    digits = 0 if values.max() > 50 else 1
    bins = pd.qcut(values, 6, duplicates="drop")
    return bins.cat.rename_categories([f"≤{i.right:.{digits}f}" for i in bins.cat.categories])


def conversion_by_feature(leads: pd.DataFrame, directory: Path) -> None:
    columns = [
        "offer_views_last_7d",
        "minutes_since_abandonment",
        "days_to_policy_expiry",
        "sessions_last_7d",
        "price",
        "discount_percent",
        "has_previous_purchase",
        "visited_offer_page",
        "incoming_call_last_24h",
        "channel",
        "insurance_company",
        "city",
    ]
    figure, axes = plt.subplots(4, 3, figsize=(11, 11.5), sharey=True)
    for axis, column in zip(axes.flat, columns, strict=True):
        values, title = leads[column], column.replace("_", " ")
        if column == "price":
            values, title = values / 1e6, "price (millions)"
        table = _rates(leads["completed_purchase"], _groups(values))
        axis.axhline(leads["completed_purchase"].mean(), color=MUTED, linewidth=1, linestyle="--")
        axis.errorbar(
            table.index.astype(str),
            table["mean"],
            yerr=table["error"],
            fmt="o",
            color=BLUE,
            ecolor=LIGHT_BLUE,
            elinewidth=2.5,
            markersize=6,
        )
        axis.set_title(title)
        axis.margins(x=0.1)
        axis.grid(axis="x", visible=False)
        if column in ("insurance_company", "city"):
            axis.tick_params(axis="x", rotation=55, labelsize=8)
    axes[0, 0].set_ylim(0, None)
    _percent(axes[0, 0].yaxis)
    title = "Conversion rate by feature, before the test period\n(95% intervals; dashed = average)"
    _save(figure, directory, "03_conversion_by_feature", title)


def model_comparison(comparison: pd.DataFrame, directory: Path) -> None:
    names = list(dict.fromkeys(comparison["model"]))
    panels = {
        "pr_auc": "PR-AUC (higher is better)",
        "calibration_error": "Calibration error (lower is better)",
    }
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, (metric, title) in zip(axes, panels.items(), strict=True):
        for position, name in enumerate(names):
            values = comparison.loc[comparison["model"] == name, metric]
            axis.scatter(values, [position] * len(values), color=LIGHT_BLUE, s=40)
            axis.scatter(values.mean(), position, color=BLUE, s=70, zorder=3)
            axis.annotate(
                f"{values.mean():.3f}",
                (values.mean(), position),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        axis.set_title(title)
        axis.set_xlim(-0.06 * comparison[metric].max(), comparison[metric].max() * 1.12)
    axes[0].set_yticks(range(len(names)), [name.replace("_", " ") for name in names])
    axes[0].set_ylim(len(names) - 0.5, -0.7)
    title = "Rolling validation by month (light = one month, dark = mean)"
    _save(figure, directory, "04_model_comparison", title)


def learning_curve(curve: pd.DataFrame, winner: str, directory: Path) -> None:
    """Compare nested windows within a fixed validation month in each panel."""
    models = sorted(curve["model"].unique(), key=lambda name: name != winner)
    folds = sorted(curve["fold"].unique())
    figure, axes = plt.subplots(
        len(models), len(folds), figsize=(4 * len(folds), 6.2), sharey=True, squeeze=False
    )
    for row, model in enumerate(models):
        for col, fold in enumerate(folds):
            axis = axes[row, col]
            points = curve[(curve["model"] == model) & (curve["fold"] == fold)]
            sizes = points["train_leads"]
            training, validation = points["train_pr_auc"], points["validation_pr_auc"]
            axis.fill_between(sizes, training, validation, color=LIGHT_BLUE, alpha=0.22, lw=0)
            axis.plot(sizes, training, "o-", color=BLUE, lw=2, label="Train")
            axis.plot(sizes, validation, "s--", color=ORANGE, lw=2, label="Validation")
            axis.set_xticks(sizes, [f"{n:,}" for n in sizes], fontsize=8)
            axis.grid(axis="x", visible=False)
            axis.margins(x=0.1, y=0.12)
            gap = training.iloc[-1] - validation.iloc[-1]
            axis.set_title(f"Full history gap  {gap:+.3f}", loc="right", fontsize=9, color=MUTED)
            if row == 0:
                axis.set_title(f"{pd.Timestamp(fold):%B %Y}", loc="left", fontweight="bold")
            if col == 0:
                label = (
                    "Logistic regression"
                    if model == "logistic"
                    else model.replace("_", " ").capitalize()
                )
                axis.set_ylabel(f"{label}\nAverage precision")
            if row == len(models) - 1:
                axis.set_xlabel("Training leads")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", ncols=2)
    _save(figure, directory, "10_learning_curve", "Learning curves by validation month")


def feature_effects(pipeline: Pipeline, directory: Path, top: int = 16) -> None:
    names = pipeline.named_steps["encode"].get_feature_names_out()
    effects = pd.Series(pipeline[-1].coef_[0], index=[n.replace("_", " ") for n in names])
    effects = effects[effects.abs().sort_values(ascending=False).index[:top]].sort_values()
    figure, axis = plt.subplots(figsize=(8.5, 5.6))
    colors = [BLUE if value > 0 else ORANGE for value in effects]
    axis.barh(effects.index, effects, color=colors, height=0.65)
    axis.axvline(0, color=AXIS, linewidth=1)
    axis.set_xlabel("Change in log-odds: per standard deviation (numbers), or if in the category")
    axis.grid(axis="y", visible=False)
    title = "What raises (blue) and lowers (orange) a score"
    _save(figure, directory, "05_feature_effects", title)


def cumulative_gains(y: np.ndarray, rankings: dict[str, np.ndarray], directory: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    for (name, p), color in zip(rankings.items(), (BLUE, ORANGE), strict=True):
        # One point per distinct score: tied leads are reached in proportion.
        ties = pd.DataFrame({"y": y, "p": p}).groupby("p")["y"].agg(["size", "sum"]).iloc[::-1]
        share = np.concatenate([[0], ties["size"].cumsum() / len(y)])
        buyers = np.concatenate([[0], ties["sum"].cumsum() / y.sum()])
        axis.plot(share, buyers, color=color, linewidth=2, label=name)
    axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="Random calls")
    axis.set(xlabel="Share of leads called", ylabel="Share of buyers reached")
    axis.set(xlim=(0, 1), ylim=(0, 1.01))
    _percent(axis.xaxis, axis.yaxis)
    axis.legend(loc="lower right")
    title = "Buyers reached for a given call capacity (test)"
    _save(figure, directory, "06_cumulative_gains", title)


def calibration(tables: dict[str, pd.DataFrame], cutoff: pd.Timestamp, directory: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.8, 5.6))
    limit = max(t[["predicted", "observed"]].to_numpy().max() for t in tables.values()) * 1.08
    axis.plot([0, limit], [0, limit], color=MUTED, linewidth=1, linestyle="--", label="Perfect")
    for (name, table), color, marker in zip(tables.items(), (ORANGE, BLUE), "so", strict=True):
        axis.plot(
            table["predicted"],
            table["observed"],
            color=color,
            marker=marker,
            markersize=7,
            linewidth=2,
            label=name,
        )
    axis.set(xlabel="Predicted probability", ylabel="Observed conversion")
    axis.set(xlim=(0, limit), ylim=(0, limit))
    _percent(axis.xaxis, axis.yaxis)
    axis.legend(loc="upper left")
    title = (
        f"Calibration on test leads from {cutoff:%d %B},\n"
        "before and after recalibrating on earlier test leads"
    )
    _save(figure, directory, "07_calibration", title)


def tier_conversion(tiers: pd.DataFrame, average: float, directory: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.6, 4.4))
    bars = axis.bar(tiers["tier"], tiers["conversion_rate"], color=BLUE, width=0.55)
    labels = [f"{r.conversion_rate:.1%}\n{r.leads:,} leads" for r in tiers.itertuples()]
    background = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
    axis.bar_label(bars, labels, padding=5, bbox=background, zorder=4)
    axis.axhline(average, color=MUTED, linewidth=1, linestyle="--", label=f"Average {average:.1%}")
    axis.set_ylim(0, max(0.05, tiers["conversion_rate"].max() * 1.25))
    axis.legend(loc="upper right")
    axis.grid(axis="x", visible=False)
    _percent(axis.yaxis)
    title = "Actual conversion by priority tier (test)"
    _save(figure, directory, "08_tier_conversion", title)


def monitoring(
    checks: pd.DataFrame,
    psi_limits: tuple[float, float],
    calibration_limits: tuple[float, float],
    directory: Path,
) -> None:
    psi = checks[checks["metric"].str.startswith("psi:")].iloc[::-1]
    names = [m.removeprefix("psi:").replace("_", " ") for m in psi["metric"]]
    figure, (drift, outcome) = plt.subplots(1, 2, figsize=(12, 5.4), width_ratios=[1.5, 1])
    bars = drift.barh(names, psi["value"], color=[STATUS[s] for s in psi["status"]], height=0.6)
    drift.bar_label(bars, [f"{v:.4f}" for v in psi["value"]], padding=4, fontsize=9, color=MUTED)
    for level, name in zip(psi_limits, ("warning", "alert"), strict=True):
        drift.axvline(level, color=STATUS[name], linewidth=1.5, linestyle="--")
        drift.text(level, len(psi) - 0.4, f" {name}", color=MUTED)
    drift.set_xlim(0, max(psi_limits[1] * 1.2, psi["value"].max() * 1.15))
    drift.set_title("Have inputs or scores shifted? (PSI against training)")
    drift.grid(axis="y", visible=False)

    outcome.set_title("Calibration and purchase rate")
    rate = checks[checks["metric"] == "conversion_rate"]
    if not rate.empty:
        row = rate.iloc[0]
        outcome.text(
            0.5,
            -0.10,
            f"Training {row.reference_value:.2%}   →   Current {row.value:.2%}"
            f"   ({row.status})",
            transform=outcome.transAxes,
            ha="center",
            color=STATUS[row.status],
            fontsize=10,
        )

    ratio = checks[checks["metric"] == "predicted_to_observed"]
    if ratio.empty:
        no_buyers = (checks["metric"] == "zero_purchases").any() or (
            not rate.empty and rate["value"].iloc[0] == 0
        )
        message = "No recorded purchases" if no_buyers else "Waiting for more labelled data"
        color = STATUS["alert"] if no_buyers else MUTED
        outcome.text(0.5, 0.5, message, ha="center", color=color)
        outcome.set_axis_off()
    else:
        value, state = ratio["value"].iloc[0], ratio["status"].iloc[0]
        for level, name in zip(calibration_limits, ("warning", "alert"), strict=True):
            for side in (1 - level, 1 + level):
                outcome.axhline(side, color=STATUS[name], linewidth=1.5, linestyle="--")
            outcome.text(0.99, 1 + level, name, color=MUTED, ha="right", va="bottom")
        outcome.axhline(1, color=AXIS, linewidth=1)
        outcome.scatter([0.5], [value], color=STATUS[state], s=110, zorder=3)
        outcome.annotate(
            f"{value:.2f} ({state})", (0.5, value), xytext=(12, -4), textcoords="offset points"
        )
        reach = max(0.35, abs(value - 1) * 1.2)
        outcome.set(xlim=(0, 1), ylim=(1 - reach, 1 + reach), xticks=[])
        outcome.set_ylabel("Predicted / observed conversion")
    _save(figure, directory, "09_monitoring", "Monitoring: leads after training")
