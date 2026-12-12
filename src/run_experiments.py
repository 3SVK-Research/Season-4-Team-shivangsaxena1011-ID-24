"""Reproducible experiment suite & figure generator for AdaptGuard."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from adaptguard.forgetting_bench import BenchmarkResult, run_single_benchmark
from adaptguard.text_bench import TextBenchResult, run_text_benchmark

SEEDS = [42, 123, 456]


def run_all_experiments() -> pd.DataFrame:
    """Execute mixing-ratio, curation, and LoRA-rank ablations across 3 seeds."""
    records: list[dict] = []

    # 1. Mixing ratio sweep: static vs curriculum
    for schedule in ("static", "curriculum"):
        for ratio in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            if schedule == "curriculum" and ratio == 0.0:
                continue
            for seed in SEEDS:
                res: BenchmarkResult = run_single_benchmark(
                    seed=seed,
                    general_ratio=ratio,
                    schedule=schedule,
                    curation_mode="curated",
                    lora_r=16,
                )
                row = asdict(res)
                row["experiment"] = "mixing_sweep"
                records.append(row)

    # 2. Curation ablation: raw vs curated
    for ratio in (0.0, 0.4):
        for seed in SEEDS:
            res = run_single_benchmark(
                seed=seed,
                general_ratio=ratio,
                schedule="static",
                curation_mode="raw",
                lora_r=16,
            )
            row = asdict(res)
            row["experiment"] = "curation_ablation"
            records.append(row)

    # 3. LoRA rank ablation
    for lora_r in (4, 8, 32):
        for seed in SEEDS:
            res = run_single_benchmark(
                seed=seed,
                general_ratio=0.4,
                schedule="static",
                curation_mode="curated",
                lora_r=lora_r,
            )
            row = asdict(res)
            row["experiment"] = "lora_ablation"
            records.append(row)

    return pd.DataFrame(records)


def plot_mixing_tradeoff(df: pd.DataFrame, out_path: Path) -> None:
    """Plot Domain Accuracy, General Retention, and Harmonic Score vs General Ratio."""
    sweep = df[df["experiment"] == "mixing_sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=180)

    for schedule, color, marker in [("static", "#2563eb", "o"), ("curriculum", "#059669", "s")]:
        sub = sweep[sweep["schedule"] == schedule]
        agg = sub.groupby("general_ratio").agg(
            gen_mean=("post_general_acc", "mean"),
            gen_std=("post_general_acc", "std"),
            dom_mean=("post_domain_acc", "mean"),
            dom_std=("post_domain_acc", "std"),
            harm_mean=("harmonic_score", "mean"),
            harm_std=("harmonic_score", "std"),
            forget_mean=("forgetting_delta", "mean"),
            forget_std=("forgetting_delta", "std"),
        ).reset_index()

        x = agg["general_ratio"] * 100
        axes[0].errorbar(
            x, agg["gen_mean"] * 100, yerr=agg["gen_std"] * 100,
            label=f"General Retention ({schedule})", color=color, marker=marker, capsize=3, linewidth=2
        )
        axes[0].errorbar(
            x, agg["dom_mean"] * 100, yerr=agg["dom_std"] * 100,
            label=f"Domain Accuracy ({schedule})", color=color, marker=marker, linestyle="--", capsize=3, linewidth=1.8, alpha=0.8
        )
        axes[1].errorbar(
            x, agg["harm_mean"] * 100, yerr=agg["harm_std"] * 100,
            label=f"Harmonic Score ({schedule})", color=color, marker=marker, capsize=3, linewidth=2
        )

    axes[0].set_title("Domain Specialization vs. General Retention", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("General Replay Ratio (%)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].set_title("Balanced Harmonic Score Across Replay Ratios", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("General Replay Ratio (%)")
    axes[1].set_ylabel("Harmonic Score (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablations(df: pd.DataFrame, out_path: Path) -> None:
    """Plot Curation (Raw vs Curated) and LoRA Rank ablations."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)

    # Panel 1: Curation ablation
    raw_sub = df[df["experiment"] == "curation_ablation"]
    cur_sub = df[(df["experiment"] == "mixing_sweep") & (df["schedule"] == "static") & (df["general_ratio"].isin([0.0, 0.4]))]
    comb = pd.concat([raw_sub, cur_sub], ignore_index=True)
    c_agg = comb.groupby(["general_ratio", "curation_mode"]).agg(
        dom=("post_domain_acc", "mean"),
        gen=("post_general_acc", "mean"),
        harm=("harmonic_score", "mean"),
    ).reset_index()

    labels = ["0% Replay\n(Raw)", "0% Replay\n(Curated)", "40% Replay\n(Raw)", "40% Replay\n(Curated)"]
    order = [(0.0, "raw"), (0.0, "curated"), (0.4, "raw"), (0.4, "curated")]
    dom_vals, gen_vals, harm_vals = [], [], []
    for r, mode in order:
        row = c_agg[(c_agg["general_ratio"] == r) & (c_agg["curation_mode"] == mode)].iloc[0]
        dom_vals.append(row["dom"] * 100)
        gen_vals.append(row["gen"] * 100)
        harm_vals.append(row["harm"] * 100)

    x_pos = range(len(labels))
    w = 0.25
    axes[0].bar([i - w for i in x_pos], dom_vals, width=w, label="Domain Acc", color="#3b82f6")
    axes[0].bar(x_pos, gen_vals, width=w, label="General Acc", color="#10b981")
    axes[0].bar([i + w for i in x_pos], harm_vals, width=w, label="Harmonic Score", color="#6366f1")
    axes[0].set_xticks(list(x_pos))
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Impact of AdaptGuard Curation & Replay", fontsize=11, fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: LoRA rank ablation at 40% replay
    lora_sub = pd.concat([
        df[df["experiment"] == "lora_ablation"],
        df[(df["experiment"] == "mixing_sweep") & (df["schedule"] == "static") & (df["general_ratio"] == 0.4)],
    ], ignore_index=True)
    l_agg = lora_sub.groupby("lora_r").agg(
        dom=("post_domain_acc", "mean"),
        gen=("post_general_acc", "mean"),
        harm=("harmonic_score", "mean"),
    ).reset_index().sort_values("lora_r")

    axes[1].plot(l_agg["lora_r"], l_agg["dom"] * 100, marker="o", label="Domain Acc", linewidth=2, color="#3b82f6")
    axes[1].plot(l_agg["lora_r"], l_agg["gen"] * 100, marker="s", label="General Retention", linewidth=2, color="#10b981")
    axes[1].plot(l_agg["lora_r"], l_agg["harm"] * 100, marker="^", label="Harmonic Score", linewidth=2, color="#6366f1")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([4, 8, 16, 32])
    axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[1].set_xlabel("LoRA Rank (r)")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("LoRA Rank Sensitivity (40% General Replay)", fontsize=11, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_text_experiments() -> pd.DataFrame:
    """Execute end-to-end NLP text curation + PyTorch LoRA benchmark across 3 seeds."""
    configs = [
        ("raw", 0.0, "static"),
        ("curated", 0.0, "static"),
        ("raw", 0.4, "static"),
        ("curated", 0.4, "static"),
        ("curated", 0.4, "curriculum"),
    ]
    rows: list[dict] = []
    for mode, ratio, sched in configs:
        for seed in SEEDS:
            res, report = run_text_benchmark(
                seed=seed, curation_mode=mode, general_ratio=ratio, schedule=sched, lora_r=16
            )
            row = asdict(res)
            row["removed_count"] = (
                report.input_count - report.output_count if report is not None else 0
            )
            rows.append(row)
    return pd.DataFrame(rows)


def plot_text_benchmark(df: pd.DataFrame, out_path: Path) -> None:
    """Plot end-to-end NLP text curation + LoRA forgetting results."""
    agg = (
        df.groupby(["curation_mode", "general_ratio", "schedule"])
        .agg(
            gen=("post_general_acc", "mean"),
            dom=("post_domain_acc", "mean"),
            harm=("harmonic_score", "mean"),
        )
        .reset_index()
    )
    order = [
        ("raw", 0.0, "static", "0% Replay\n(Raw)"),
        ("curated", 0.0, "static", "0% Replay\n(Curated)"),
        ("raw", 0.4, "static", "40% Static\n(Raw)"),
        ("curated", 0.4, "static", "40% Static\n(Curated)"),
        ("curated", 0.4, "curriculum", "40% Curric.\n(Curated)"),
    ]
    labels, gens, doms, harms = [], [], [], []
    for mode, ratio, sched, lbl in order:
        row = agg[
            (agg["curation_mode"] == mode)
            & (agg["general_ratio"] == ratio)
            & (agg["schedule"] == sched)
        ].iloc[0]
        labels.append(lbl)
        gens.append(row["gen"] * 100)
        doms.append(row["dom"] * 100)
        harms.append(row["harm"] * 100)

    fig, ax = plt.subplots(figsize=(8.8, 4.2), dpi=180)
    x = range(len(labels))
    w = 0.25
    ax.bar([i - w for i in x], doms, width=w, label="Domain Acc (Text)", color="#3b82f6")
    ax.bar(x, gens, width=w, label="General Retention (Text)", color="#10b981")
    ax.bar([i + w for i in x], harms, width=w, label="Harmonic Score", color="#6366f1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Test Accuracy / Score (%)")
    ax.set_title("End-to-End NLP Text Curation + LoRA Benchmark (3 Seeds)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    results_dir = ROOT / "results"
    assets_dir = ROOT / "assets"
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    df = run_all_experiments()
    df.to_csv(results_dir / "experiment_results.csv", index=False)

    summary = (
        df.groupby(["experiment", "curation_mode", "schedule", "general_ratio", "lora_r"])
        .agg(
            base_general_acc=("base_general_acc", "mean"),
            post_general_acc=("post_general_acc", "mean"),
            post_general_std=("post_general_acc", "std"),
            post_domain_acc=("post_domain_acc", "mean"),
            post_domain_std=("post_domain_acc", "std"),
            forgetting_delta=("forgetting_delta", "mean"),
            harmonic_score=("harmonic_score", "mean"),
            win_rate_proxy=("win_rate_proxy", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    with (results_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_mixing_tradeoff(df, assets_dir / "forgetting_tradeoff.png")
    plot_ablations(df, assets_dir / "ablation_lora_curation.png")

    text_df = run_text_experiments()
    text_df.to_csv(results_dir / "text_results.csv", index=False)
    text_summary = (
        text_df.groupby(["curation_mode", "schedule", "general_ratio"])
        .agg(
            raw_domain_count=("raw_domain_count", "mean"),
            curated_domain_count=("curated_domain_count", "mean"),
            base_general_acc=("base_general_acc", "mean"),
            post_general_acc=("post_general_acc", "mean"),
            post_domain_acc=("post_domain_acc", "mean"),
            forgetting_delta=("forgetting_delta", "mean"),
            harmonic_score=("harmonic_score", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    with (results_dir / "text_summary.json").open("w", encoding="utf-8") as f:
        json.dump(text_summary, f, indent=2)
    plot_text_benchmark(text_df, assets_dir / "text_nlp_benchmark.png")

    print(
        f"Completed {len(df)} subspace runs and {len(text_df)} NLP text runs. "
        f"Saved results to {results_dir} and plots to {assets_dir}."
    )


if __name__ == "__main__":
    main()
