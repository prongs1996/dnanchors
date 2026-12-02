#!/usr/bin/env python3
"""Regenerate paper and supplementary figures cleanly from results/ into outputs/figures/."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_E2E = REPO_ROOT / "results/end_to_end"
RESULTS_BENCH = REPO_ROOT / "results/benchmarks"

C_WO = "#5B6FD8"
C_WI = "#139E85"
C_DARK = "#0F172A"


def setup_rc():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.6,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def load_suite_pairs(folder: str):
    d = RESULTS_E2E / folder
    raw = json.loads((d / "summary.json").read_text(encoding="ascii"))
    s = raw[next(iter(raw.keys()))]
    rows = list(csv.DictReader((d / "per_run.csv").open(encoding="ascii")))
    by_run: dict[int, dict[str, float]] = {}
    for r in rows:
        by_run.setdefault(int(r["run"]), {})[r["variant"]] = float(r["mean_coverage"])
    pairs = [(run, by_run[run]["without-anchors"], by_run[run]["with-anchors"]) for run in sorted(by_run)]
    return s, pairs


def plot_paired_bars(ax, items, title, *, ymax=None, label_bars=False):
    x = np.arange(len(items))
    w = 0.36
    rng = np.random.default_rng(7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0", lw=0.8)
    for i, (lbl, folder) in enumerate(items):
        s, pairs = load_suite_pairs(folder)
        wo_m, wo_sd = s["without-anchors"]["mean_coverage"], s["without-anchors"]["sample_sd_across_run_means"]
        wi_m, wi_sd = s["with-anchors"]["mean_coverage"], s["with-anchors"]["sample_sd_across_run_means"]
        red = s["paired_difference"]["relative_reduction_pct"]
        ci = s["paired_difference"]["bootstrap_95pct_ci"]
        sig = ci[0] > 0 or ci[1] < 0
        add_lbl = label_bars and i == 0
        ax.bar(i - w / 2, wo_m, w, yerr=wo_sd, capsize=4.0, color=C_WO, alpha=0.85, edgecolor="#3730a3", lw=0.9, label="Without anchors (50 parity)" if add_lbl else None, zorder=2)
        ax.bar(i + w / 2, wi_m, w, yerr=wi_sd, capsize=4.0, color=C_WI, alpha=0.85, edgecolor="#065f46", lw=0.9, label="With anchors (40 parity + 8 nt anchor)" if add_lbl else None, zorder=2)
        jitter = rng.uniform(-0.045, 0.045, size=len(pairs))
        for (_, p_wo, p_wi), j in zip(pairs, jitter):
            ax.plot([i - w / 2 + j, i + w / 2 + j], [p_wo, p_wi], color="#0f172a", alpha=0.18, lw=0.85, zorder=3)
            ax.scatter([i - w / 2 + j], [p_wo], color="#1e1b4b", s=13, alpha=0.58, zorder=4)
            ax.scatter([i + w / 2 + j], [p_wi], color="#042f2e", s=13, alpha=0.58, zorder=4)
        peak = max(wo_m + wo_sd, wi_m + wi_sd, max(p[1] for p in pairs), max(p[2] for p in pairs))
        ax.text(i - w / 2, max(wo_m + wo_sd, max(p[1] for p in pairs)) + 0.55, f"{wo_m:.1f}x", ha="center", fontsize=10.5, color="#1e293b")
        ax.text(i + w / 2, max(wi_m + wi_sd, max(p[2] for p in pairs)) + 0.55, f"{wi_m:.1f}x", ha="center", fontsize=10.5, color="#065f46")
        sign = "−" if red >= 0 else "+"
        annot = f"{sign}{abs(red):.1f}%" if sig else f"{sign}{abs(red):.1f}% (n.s.)"
        ax.text(i, peak + 2.6, annot, ha="center", weight="bold" if sig else "normal", fontsize=11.8 if sig else 10.2, color=C_DARK if sig else "#64748b")
    ax.set_xticks(x, [lbl for lbl, _ in items])
    ax.tick_params(labelsize=11.0)
    ax.set_title(title, loc="left", weight="bold", fontsize=12.0, pad=10)
    if ymax is not None:
        ax.set_ylim(0, ymax)


def make_all(out_dir: Path) -> None:
    setup_rc()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fig. 2: Positional error profiles
    d2 = json.loads((RESULTS_BENCH / "exp_a_positional.json").read_text(encoding="ascii"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))
    for key, label, col in [("dbma", "DBMA", "#4F46E5"), ("poa", "POA", "#D97706"), ("bbs", "BBS", "#0D9488")]:
        ms_x = np.arange(110)
        ax1.plot(ms_x, np.array(d2["ms_nanopore_110"][f"{key}_without"]["per_pos_err_rate"]) * 100, "--", color=col, lw=1.7, alpha=0.72, label=f"{label} (no anchor)")
        ax1.plot(ms_x, np.array(d2["ms_nanopore_110"][f"{key}_with"]["per_pos_err_rate"]) * 100, "-", color=col, lw=2.3, label=f"{label} (+ anchor)")
        rs_x = np.arange(176)
        ax2.plot(rs_x, np.array(d2["real_rs_176"][f"{key}_without"]["per_pos_err_rate"]) * 100, "--", color=col, lw=1.7, alpha=0.72)
        ax2.plot(rs_x, np.array(d2["real_rs_176"][f"{key}_with"]["per_pos_err_rate"]) * 100, "-", color=col, lw=2.3)
    ax1.axvspan(51, 59, color="#E2E8F0", alpha=0.75, zorder=0)
    ax2.axvspan(84, 92, color="#E2E8F0", alpha=0.75, zorder=0)
    ax1.set_title("a) Microsoft nanopore (110 nt, 10x)", loc="left", weight="bold")
    ax2.set_title("b) Our nanopore RS (176 nt, 10x)", loc="left", weight="bold")
    ax1.set_xlabel("Nucleotide position"); ax2.set_xlabel("Nucleotide position")
    ax1.set_ylabel("Positional error rate (%)")
    ax1.grid(axis="y", color="#E2E8F0"); ax2.grid(axis="y", color="#E2E8F0")
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.12, wspace=0.18)
    fig.savefig(out_dir / "fig2_positional_error.pdf"); plt.close(fig)

    # Fig. 4: Wet-lab RS end-to-end
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 4.55), sharey=True)
    plot_paired_bars(ax1, [("BBS", "real_rs_bbs"), ("Ensemble", "real_rs_ensemble")], "a) Original RS (~9.55% edit)", ymax=41.0, label_bars=True)
    plot_paired_bars(ax2, [("BBS", "real_matched_rs_bbs"), ("Ensemble", "real_matched_rs_ensemble")], "b) 5.41%-matched RS", ymax=41.0)
    ax1.set_ylabel("Mean smallest successful\ncoverage (reads / 255)", fontsize=12.0)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=2, frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")
    fig.subplots_adjust(left=0.125, right=0.985, top=0.81, bottom=0.10, wspace=0.16)
    fig.savefig(out_dir / "fig4_wetlab_rs_retrieval.pdf"); plt.close(fig)

    # Fig. 5: Simulated RS & IRA LDPC end-to-end
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 4.55), sharey=True)
    plot_paired_bars(ax1, [("BBS", "rs_nn_bbs"), ("Ensemble", "rs_nn_ensemble")], "a) Reed-Solomon (Seq2seqRNN-176)", ymax=26.5, label_bars=True)
    plot_paired_bars(ax2, [("BBS", "ldpc_nn_bbs"), ("Ensemble", "ldpc_nn_ensemble")], "b) Long-block IRA LDPC (Seq2seqRNN-176)", ymax=26.5)
    ax1.set_ylabel("Mean smallest successful\ncoverage (reads / 255)", fontsize=12.0)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=2, frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")
    fig.subplots_adjust(left=0.125, right=0.985, top=0.81, bottom=0.10, wspace=0.16)
    fig.savefig(out_dir / "fig5_nn_rs_ldpc_retrieval.pdf"); plt.close(fig)

    # Fig. S2: Wet-lab LDPC coset-replay
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 4.7), sharey=True, gridspec_kw={"width_ratios": [1.55, 1.0]})
    plot_paired_bars(
        ax1,
        [("LDPC*\nBBS", "real_matched_ldpc_coset_bbs"), ("LDPC*\nEns.", "real_matched_ldpc_coset_ensemble"),
         ("RS (ref.)\nBBS", "real_matched_rs_bbs"), ("RS (ref.)\nEns.", "real_matched_rs_ensemble")],
        "a) 5.41%-matched reads (LDPC* vs. RS)", ymax=21.0, label_bars=True,
    )
    ax1.axvline(1.5, color="#cbd5e1", ls="--", lw=1.1)
    plot_paired_bars(
        ax2,
        [("LDPC*\nBBS", "real_ldpc_coset_bbs"), ("LDPC*\nEns.", "real_ldpc_coset_ensemble")],
        "b) Original LDPC (~1.27% edit)", ymax=21.0,
    )
    ax1.set_ylabel("Mean smallest successful\ncoverage (reads / 255)", fontsize=11.8)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=2, frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")
    fig.subplots_adjust(left=0.115, right=0.985, top=0.81, bottom=0.14, wspace=0.12)
    fig.savefig(out_dir / "figS2_ldpc_coset_replay.pdf"); plt.close(fig)

    print(f"Generated figures in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/figures")
    make_all(parser.parse_args().output_dir)
