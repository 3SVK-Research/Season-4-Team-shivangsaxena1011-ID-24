import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from adaptguard.data_curation import CurationConfig, DataSample, curate_dataset, mix_domain_and_general


def test_curate_removes_duplicates_short_and_leakage():
    samples = [
        DataSample("1", "short", "too short"),
        DataSample("2", "How do we configure Kubernetes HPA autoscaling?", "Use HorizontalPodAutoscaler targeting CPU or custom metrics across pods."),
        DataSample("3", "How do we configure Kubernetes HPA autoscaling?", "Use HorizontalPodAutoscaler targeting CPU or custom metrics across pods."),
        DataSample("4", "How do we configure Kubernetes HPA autoscaling?", "Use HorizontalPodAutoscaler targeting CPU or custom metrics across pods in production."),
        DataSample("5", "Explain S3 bucket encryption defaults in AWS", "Amazon S3 applies SSE-S3 AES-256 server-side encryption automatically for new objects."),
    ]
    curated, report = curate_dataset(
        samples,
        CurationConfig(jaccard_dedup_threshold=0.75),
        eval_prompts=["Explain S3 bucket encryption defaults in AWS"],
    )
    assert report.input_count == 5
    assert report.filtered_length == 1
    assert report.exact_duplicates_removed == 1
    assert report.near_duplicates_removed == 1
    assert report.leakage_removed == 1
    assert report.output_count == 1
    assert curated[0].sample_id == "2"


def test_curriculum_mixing_anneals_general_ratio():
    dom = [DataSample(f"d{i}", f"Domain prompt {i}?", f"Domain answer {i} with details.") for i in range(20)]
    gen = [DataSample(f"g{i}", f"General prompt {i}?", f"General answer {i} with details.") for i in range(20)]

    batches = mix_domain_and_general(dom, gen, general_ratio=0.4, total_budget=10, schedule="curriculum", num_epochs=3, seed=42)
    assert len(batches) == 3
    gen_counts = [sum(1 for s in b if s.sample_id.startswith("g")) for b in batches]
    assert gen_counts[0] > gen_counts[1] > gen_counts[2]
