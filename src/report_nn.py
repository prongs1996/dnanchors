"""Publication plots and failure-aware summaries for NN-simulated RS experiments."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VARIANTS = ("without-anchors", "with-anchors")
COLORS = ("#6875F5", "#13A88A")


def average(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def plot(groups: dict[str, list[float]], title: str, destination: Path, n_expected: int, subtitle: str) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "font.size": 12})
    fig, ax = plt.subplots(figsize=(9.8, 6.4))
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.22, top=0.80)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9e0e8")
    for x, (variant, color) in enumerate(zip(VARIANTS, COLORS)):
        values = groups[variant]
        if values:
            mean = average(values)
            assert mean is not None
            ax.bar(x, mean, color=color, alpha=0.86, width=0.55)
            offsets = np.linspace(-0.18, 0.18, len(values)) if len(values) > 1 else np.array([0.0])
            ax.scatter(x + offsets, values, color=color, edgecolors="#182230", zorder=3)
            ax.annotate(f"{mean:.3f}", (x, mean), xytext=(0, 12), textcoords="offset points", ha="center", weight="bold")
        ax.text(
            x,
            -0.14,
            f"{len(values)}/{n_expected} complete run means",
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=10,
        )
    ax.set_xticks([0, 1], ["Without anchors", "With anchors"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, max([1.0] + [v for a in groups.values() for v in a]) * 1.22)
    ax.set_ylabel("Smallest successful tested coverage (reads / 255)")
    ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(title, fontsize=16, weight="bold", y=0.94)
    fig.text(0.5, 0.87, subtitle, ha="center", fontsize=10)
    fig.savefig(destination, metadata={"Date": None})
    fig.savefig(destination.with_suffix(".png"), dpi=150)
    plt.close(fig)


def aggregate(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    rows = [json.loads(p.read_text()) for p in sorted(root.glob("*/run_*/piece_*/*/summary.json"))]
    fields = [
        "condition",
        "run",
        "piece",
        "variant",
        "status",
        "smallest_successful_reads_tested",
        "coverage",
        "maximum_reads_tested",
        "exact_over_configured_range",
    ]
    with (root / "per_piece.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    condition = manifest["condition"]
    group: dict[str, list[float]] = {v: [] for v in VARIANTS}
    paired: list[float] = []
    details: dict = {}
    run_rows: list[dict] = []

    subset = [r for r in rows if r["condition"] == condition]
    for run in range(1, manifest["runs"] + 1):
        means: dict[str, float | None] = {}
        for variant in VARIANTS:
            selected = [r for r in subset if r["run"] == run and r["variant"] == variant]
            success = [r for r in selected if r["coverage"] is not None]
            complete = len(selected) == 1 and len(success) == 1
            mean = average([r["coverage"] for r in success]) if complete else None
            means[variant] = mean
            run_rows.append(
                {
                    "condition": condition,
                    "run": run,
                    "variant": variant,
                    "mean_coverage": mean,
                    "pieces_recovered": len(success),
                    "pieces_expected": 1,
                    "searches_finished": len(selected),
                }
            )
            if mean is not None:
                group[variant].append(mean)
        if all(v is not None for v in means.values()):
            paired.append(float(means["without-anchors"]) - float(means["with-anchors"]))

    for variant in VARIANTS:
        s = [r for r in subset if r["variant"] == variant]
        values = group[variant]
        details[variant] = {
            "completed_searches": len(s),
            "expected_searches": manifest["runs"],
            "searches_with_no_tested_success": sum(r["coverage"] is None for r in s),
            "complete_run_means": len(values),
            "expected_runs": manifest["runs"],
            "mean_coverage": average(values),
            "sample_sd_across_run_means": statistics.stdev(values) if len(values) > 1 else None,
        }

    ci = None
    rel_red = None
    if len(paired) == manifest["runs"] and len(paired) > 1:
        rng = np.random.default_rng(20261130)
        boots = rng.choice(paired, size=(10000, len(paired)), replace=True).mean(axis=1)
        ci = np.quantile(boots, [0.025, 0.975]).tolist()
    wo_mean = details["without-anchors"]["mean_coverage"]
    wi_mean = details["with-anchors"]["mean_coverage"]
    if wo_mean and wi_mean is not None and len(paired) == manifest["runs"]:
        rel_red = 100.0 * (wo_mean - wi_mean) / wo_mean

    codec_label = manifest.get("codec", "rs").upper()
    mode_str = manifest.get("mode", "nn-simulation")
    if mode_str == "real-coset-replay":
        mode_label = "Real Wet-Lab Coset-Replay"
        sub_src = "paired real wet-lab randomized runs"
    elif mode_str == "real":
        mode_label = "Real Wet-Lab"
        sub_src = "paired real wet-lab randomized runs"
    else:
        mode_label = "NN-Simulated"
        sub_src = "paired Seq2seqRNN-176 randomized runs"
    details["paired_difference"] = {
        "complete_pairs": len(paired),
        "mean_without_minus_with": average(paired),
        "relative_reduction_pct": rel_red,
        "bootstrap_95pct_ci": ci,
        "scope": f"Paired {mode_label} randomized read-order variation ({codec_label} equal-budget design)",
    }
    details["all_requested_searches_finished"] = len(subset) == manifest["runs"] * 2
    report = {condition: details}

    title = f"{codec_label} {mode_label} ({manifest['algorithm'].upper()}) — {condition}"
    subtitle = f"Bars: means; dots: {sub_src}. Incomplete runs excluded and counted."
    plot(group, title, root / f"{condition}_average_minimum_coverage.svg", manifest["runs"], subtitle)

    grid = []
    for n in range(manifest["min_reads"], manifest["max_reads"] + 1, manifest["step"]):
        for variant in VARIANTS:
            trials = [
                r["success_by_reads"][str(n)]
                for r in subset
                if r["variant"] == variant and str(n) in r["success_by_reads"]
            ]
            grid.append(
                {
                    "condition": condition,
                    "variant": variant,
                    "reads": n,
                    "coverage": n / 255.0,
                    "successful": sum(trials),
                    "tested": len(trials),
                    "expected": manifest["runs"],
                    "observed_success_fraction": average(trials),
                    "success_fraction": average(trials) if len(trials) == manifest["runs"] else None,
                    "search_policy": manifest.get("search", "first-success"),
                }
            )
    with (root / f"{condition}_success_curve.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    with (root / "per_run.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(run_rows[0]))
        w.writeheader()
        w.writerows(run_rows)
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
