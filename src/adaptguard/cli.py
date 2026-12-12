"""Command-line interface for AdaptGuard curation, planning, and benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adaptguard.adaption_bridge import AdaptionConfig, AdaptionPipelineRunner
from adaptguard.data_curation import CurationConfig, DataSample, curate_dataset
from adaptguard.forgetting_bench import run_single_benchmark


def _load_jsonl(path: Path) -> list[DataSample]:
    samples: list[DataSample] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            samples.append(
                DataSample(
                    sample_id=str(row.get("id", idx)),
                    prompt=str(row["prompt"]),
                    completion=str(row["completion"]),
                    domain=str(row.get("domain", "domain")),
                    quality_score=row.get("quality_score"),
                )
            )
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="adaptguard", description="AdaptGuard CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_curate = sub.add_parser("curate", help="Filter and deduplicate a JSONL dataset")
    p_curate.add_argument("--input", required=True, type=Path)
    p_curate.add_argument("--output", required=True, type=Path)
    p_curate.add_argument("--jaccard", type=float, default=0.80)

    p_plan = sub.add_parser("autoscientist-plan", help="Generate Adaption AutoScientist payload")
    p_plan.add_argument("--input", required=True, type=str)
    p_plan.add_argument("--domain-rows", type=int, default=20000)
    p_plan.add_argument("--general-rows", type=int, default=8000)
    p_plan.add_argument("--lora-r", type=int, default=16)

    p_bench = sub.add_parser("benchmark", help="Run a single LoRA forgetting benchmark")
    p_bench.add_argument("--general-ratio", type=float, default=0.40)
    p_bench.add_argument("--schedule", choices=["static", "curriculum"], default="static")
    p_bench.add_argument("--lora-r", type=int, default=16)
    p_bench.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)

    if args.command == "curate":
        samples = _load_jsonl(args.input)
        curated, report = curate_dataset(
            samples, CurationConfig(jaccard_dedup_threshold=args.jaccard)
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            for s in curated:
                f.write(
                    json.dumps(
                        {"id": s.sample_id, "prompt": s.prompt, "completion": s.completion, "domain": s.domain}
                    )
                    + "\n"
                )
        print(json.dumps(report.__dict__, indent=2))
        return 0

    if args.command == "autoscientist-plan":
        cfg = AdaptionConfig(
            augmentation_domain_rows=args.domain_rows,
            augmentation_general_rows=args.general_rows,
            lora_r=args.lora_r,
            lora_alpha=2 * args.lora_r,
        )
        runner = AdaptionPipelineRunner(cfg)
        print(json.dumps(runner.run_or_simulate(args.input, dry_run=True), indent=2))
        return 0

    if args.command == "benchmark":
        res = run_single_benchmark(
            seed=args.seed,
            general_ratio=args.general_ratio,
            schedule=args.schedule,
            lora_r=args.lora_r,
        )
        print(json.dumps(res.__dict__, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
