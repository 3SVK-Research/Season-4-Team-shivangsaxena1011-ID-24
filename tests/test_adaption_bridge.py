import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from adaptguard.adaption_bridge import AdaptionConfig, AdaptionPipelineRunner


def test_dry_run_generates_valid_autoscientist_payload():
    cfg = AdaptionConfig(
        dataset_name="test-ds",
        lora_r=8,
        lora_alpha=16,
        augmentation_domain_rows=20000,
        augmentation_general_rows=8000,
    )
    runner = AdaptionPipelineRunner(config=cfg, api_key=None)
    result = runner.run_or_simulate("data/curated.jsonl", dry_run=True)

    assert result["mode"] == "dry_run"
    assert result["adapt_payload"]["estimate"] is True
    assert "reasoning_traces" in result["adapt_payload"]["recipes"]
    assert result["autoscientist_payload"]["lora_r"] == 8
    assert result["autoscientist_payload"]["augmentation_general_rows"] == 8000
    assert cfg.general_ratio == 0.4
