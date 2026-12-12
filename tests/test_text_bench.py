import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from adaptguard.text_bench import run_text_benchmark


def test_text_benchmark_end_to_end():
    res_no_rep, report = run_text_benchmark(seed=42, curation_mode="curated", general_ratio=0.0)
    res_with_rep, _ = run_text_benchmark(seed=42, curation_mode="curated", general_ratio=0.4)

    assert report is not None
    assert report.input_count == 480
    assert report.output_count < report.input_count
    assert res_with_rep.post_general_acc >= res_no_rep.post_general_acc
    assert 0.0 <= res_with_rep.post_domain_acc <= 1.0
