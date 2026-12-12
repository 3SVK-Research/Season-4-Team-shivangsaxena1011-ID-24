"""Bridge to Adaption Labs SDK (Adaptive Data, AutoScientist, Responses API).

Supports live execution when `adaption` is installed and `ADAPTION_API_KEY` is set,
as well as deterministic dry-run payload generation & cost estimation offline.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AdaptionConfig:
    """Configuration for Adaption Labs Adaptive Data + AutoScientist pipeline."""

    dataset_name: str = "adaptguard-domain-sft"
    model: str | None = None  # Auto-selected by AutoScientist when None
    training_method: str = "instruction"  # 'instruction' (SFT) or 'alignment' (DPO)
    lora_r: int = 16
    lora_alpha: int = 32
    max_iterations: int = 3
    target_win_rate: float = 0.75
    augmentation_domain_rows: int = 20000
    augmentation_general_rows: int = 8000  # 40% general replay ratio
    enable_reasoning_traces: bool = True
    blueprint: str = (
        "Provide concise, technically accurate, verifiable answers. "
        "Avoid hallucinated citations or ungrounded claims."
    )

    @property
    def general_ratio(self) -> float:
        """Effective general-to-domain augmentation ratio."""
        if self.augmentation_domain_rows <= 0:
            return 0.0
        return self.augmentation_general_rows / self.augmentation_domain_rows


class AdaptionPipelineRunner:
    """Orchestrates dataset adaptation and AutoScientist post-training runs."""

    def __init__(self, config: AdaptionConfig | None = None, api_key: str | None = None) -> None:
        self.config = config or AdaptionConfig()
        self.api_key = api_key or os.environ.get("ADAPTION_API_KEY")
        self._client = self._init_client()

    def _init_client(self) -> Any | None:
        if not self.api_key:
            return None
        try:
            from adaption import Adaption  # type: ignore[import-not-found]
        except ImportError:
            return None
        return Adaption(api_key=self.api_key)

    @property
    def is_live(self) -> bool:
        """Whether a live Adaption SDK client is configured and available."""
        return self._client is not None

    def build_adapt_payload(self, dataset_id: str, estimate: bool = False) -> dict[str, Any]:
        """Construct the Adaptive Data `datasets.adapt` request payload."""
        recipes = ["deduplication", "prompt_rephrasing"]
        if self.config.enable_reasoning_traces:
            recipes.append("reasoning_traces")
        return {
            "dataset_id": dataset_id,
            "recipes": recipes,
            "blueprint": self.config.blueprint,
            "safety_categories": ["hallucination_mitigation"],
            "estimate": estimate,
        }

    def build_autoscientist_payload(self, dataset_id: str) -> dict[str, Any]:
        """Construct the AutoScientist `autoscientist.create` request payload."""
        payload: dict[str, Any] = {
            "dataset_id": dataset_id,
            "training_method": self.config.training_method,
            "lora_r": self.config.lora_r,
            "lora_alpha": self.config.lora_alpha,
            "max_iterations": self.config.max_iterations,
            "target_win_rate": self.config.target_win_rate,
            "augmentation_domain_rows": self.config.augmentation_domain_rows,
            "augmentation_general_rows": self.config.augmentation_general_rows,
        }
        if self.config.model:
            payload["model"] = self.config.model
        return payload

    def run_or_simulate(self, local_jsonl_path: str, dry_run: bool = False) -> dict[str, Any]:
        """Execute Adaptive Data + AutoScientist live, or return validated dry-run plan."""
        if dry_run or not self.is_live:
            return {
                "mode": "dry_run",
                "reason": (
                    "Explicit dry_run=True"
                    if dry_run
                    else "ADAPTION_API_KEY or `adaption` SDK not present; returning validated payloads"
                ),
                "config": asdict(self.config),
                "input_file": local_jsonl_path,
                "adapt_payload": self.build_adapt_payload("<uploaded_dataset_id>", estimate=True),
                "autoscientist_payload": self.build_autoscientist_payload("<adapted_dataset_id>"),
            }

        dataset = self._client.datasets.upload_file(
            file_path=local_jsonl_path,
            name=self.config.dataset_name,
        )
        adapt_payload = self.build_adapt_payload(dataset.id, estimate=False)
        adapted = self._client.datasets.adapt(**adapt_payload)
        as_payload = self.build_autoscientist_payload(adapted.id)
        run = self._client.autoscientist.create(**as_payload)
        completed = self._client.autoscientist.wait_for_completion(run.id)
        return {
            "mode": "live",
            "dataset_id": dataset.id,
            "adapted_dataset_id": adapted.id,
            "autoscientist_run_id": run.id,
            "status": getattr(completed, "status", "completed"),
            "best_win_rate": getattr(completed, "best_win_rate", None),
        }
