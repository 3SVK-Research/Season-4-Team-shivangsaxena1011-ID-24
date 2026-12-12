import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from adaptguard.forgetting_bench import run_single_benchmark


def test_benchmark_runs_and_replay_reduces_forgetting():
    no_replay = run_single_benchmark(seed=42, general_ratio=0.0, base_epochs=8, adapt_epochs=6)
    with_replay = run_single_benchmark(seed=42, general_ratio=0.4, base_epochs=8, adapt_epochs=6)

    assert 0.0 <= no_replay.post_domain_acc <= 1.0
    assert 0.0 <= with_replay.post_general_acc <= 1.0
    assert with_replay.post_general_acc > no_replay.post_general_acc
    assert with_replay.forgetting_delta < no_replay.forgetting_delta
