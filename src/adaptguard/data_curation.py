"""Data curation, deduplication, leakage guarding, and domain-general mixing."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence


@dataclass(frozen=True)
class DataSample:
    """Single instruction-tuning or domain-adaptation example."""

    sample_id: str
    prompt: str
    completion: str
    domain: str = "domain"
    quality_score: float | None = None
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CurationConfig:
    """Configuration for AdaptGuard data curation and deduplication."""

    min_prompt_chars: int = 12
    min_completion_chars: int = 16
    max_completion_chars: int = 8192
    ngram_size: int = 3
    jaccard_dedup_threshold: float = 0.80
    min_quality_score: float = 0.35
    seed: int = 42


@dataclass
class CurationReport:
    """Audit trail of records retained and removed during curation."""

    input_count: int = 0
    filtered_length: int = 0
    filtered_low_quality: int = 0
    exact_duplicates_removed: int = 0
    near_duplicates_removed: int = 0
    leakage_removed: int = 0
    output_count: int = 0

    @property
    def retention_rate(self) -> float:
        """Fraction of input samples retained after curation."""
        return self.output_count / self.input_count if self.input_count else 0.0


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _word_ngrams(text: str, n: int) -> set[str]:
    tokens = _normalize_text(text).split()
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def estimate_lexical_quality(prompt: str, completion: str) -> float:
    """Compute a bounded [0, 1] heuristic quality score from diversity and structure."""
    norm_comp = _normalize_text(completion)
    tokens = norm_comp.split()
    if not tokens:
        return 0.0
    unique_ratio = len(set(tokens)) / len(tokens)
    length_factor = min(1.0, len(tokens) / 24.0)
    prompt_tokens = set(_normalize_text(prompt).split())
    echo_penalty = 0.0
    if prompt_tokens and len(tokens) <= len(prompt_tokens) + 2:
        overlap = len(prompt_tokens & set(tokens)) / max(1, len(prompt_tokens))
        if overlap > 0.85:
            echo_penalty = 0.35
    score = 0.55 * unique_ratio + 0.45 * length_factor - echo_penalty
    return max(0.0, min(1.0, score))


def curate_dataset(
    samples: Sequence[DataSample],
    config: CurationConfig | None = None,
    eval_prompts: Iterable[str] | None = None,
) -> tuple[list[DataSample], CurationReport]:
    """Filter, deduplicate, and leakage-check a collection of DataSamples."""
    cfg = config or CurationConfig()
    report = CurationReport(input_count=len(samples))

    eval_ngrams: list[set[str]] = []
    if eval_prompts is not None:
        eval_ngrams = [_word_ngrams(p, cfg.ngram_size) for p in eval_prompts if p.strip()]

    seen_hashes: set[str] = set()
    kept_ngrams: list[set[str]] = []
    ngram_index: dict[str, list[int]] = {}
    curated: list[DataSample] = []

    for sample in samples:
        p_norm = _normalize_text(sample.prompt)
        c_norm = _normalize_text(sample.completion)

        if (
            len(p_norm) < cfg.min_prompt_chars
            or len(c_norm) < cfg.min_completion_chars
            or len(c_norm) > cfg.max_completion_chars
        ):
            report.filtered_length += 1
            continue

        q_score = (
            sample.quality_score
            if sample.quality_score is not None
            else estimate_lexical_quality(sample.prompt, sample.completion)
        )
        if q_score < cfg.min_quality_score:
            report.filtered_low_quality += 1
            continue

        digest = hashlib.sha256(f"{p_norm}\n{c_norm}".encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            report.exact_duplicates_removed += 1
            continue

        prompt_grams = _word_ngrams(p_norm, cfg.ngram_size)
        if eval_ngrams and any(
            _jaccard(prompt_grams, eg) >= cfg.jaccard_dedup_threshold for eg in eval_ngrams
        ):
            report.leakage_removed += 1
            continue

        combined_grams = _word_ngrams(f"{p_norm} {c_norm}", cfg.ngram_size)
        candidate_ids: set[int] = set()
        for gram in combined_grams:
            if gram in ngram_index:
                candidate_ids.update(ngram_index[gram])

        is_near_dup = any(
            _jaccard(combined_grams, kept_ngrams[idx]) >= cfg.jaccard_dedup_threshold
            for idx in candidate_ids
        )
        if is_near_dup:
            report.near_duplicates_removed += 1
            continue

        seen_hashes.add(digest)
        new_idx = len(kept_ngrams)
        kept_ngrams.append(combined_grams)
        for gram in combined_grams:
            ngram_index.setdefault(gram, []).append(new_idx)

        curated.append(sample)

    report.output_count = len(curated)
    return curated, report


def mix_domain_and_general(
    domain_samples: Sequence[DataSample],
    general_samples: Sequence[DataSample],
    general_ratio: float = 0.40,
    total_budget: int | None = None,
    schedule: str = "static",
    num_epochs: int = 1,
    seed: int = 42,
) -> list[list[DataSample]]:
    """Build per-epoch mixed batches of domain and general replay samples.

    Args:
        domain_samples: Target domain training samples.
        general_samples: General capability replay samples to prevent forgetting.
        general_ratio: Target fraction of general samples in [0.0, 0.9].
        total_budget: Optional cap on samples per epoch (defaults to len(domain_samples)).
        schedule: 'static' (constant ratio) or 'curriculum' (higher general ratio early,
            annealing down to specialize on domain later).
        num_epochs: Number of epochs to schedule.
        seed: Random seed for reproducible sampling.

    Returns:
        A list of per-epoch sample lists (length == num_epochs).
    """
    if not 0.0 <= general_ratio <= 0.9:
        raise ValueError(f"general_ratio must be in [0.0, 0.9], got {general_ratio}")
    if schedule not in {"static", "curriculum"}:
        raise ValueError(f"Unsupported schedule '{schedule}'. Use 'static' or 'curriculum'.")
    if not domain_samples:
        raise ValueError("domain_samples must not be empty.")
    if general_ratio > 0.0 and not general_samples:
        raise ValueError("general_samples must not be empty when general_ratio > 0.")

    rng = random.Random(seed)
    budget = total_budget if total_budget is not None else len(domain_samples)
    epoch_batches: list[list[DataSample]] = []

    for epoch in range(num_epochs):
        if schedule == "static" or num_epochs == 1:
            alpha = general_ratio
        else:
            # Anneal from 1.4 * general_ratio down to 0.6 * general_ratio
            progress = epoch / (num_epochs - 1)
            alpha = general_ratio * (1.4 - 0.8 * progress)
            alpha = max(0.0, min(0.9, alpha))

        n_general = int(round(budget * alpha))
        n_domain = max(1, budget - n_general)

        dom_pool = list(domain_samples)
        rng.shuffle(dom_pool)
        if n_domain <= len(dom_pool):
            chosen_dom = dom_pool[:n_domain]
        else:
            chosen_dom = [rng.choice(dom_pool) for _ in range(n_domain)]

        chosen_gen: list[DataSample] = []
        if n_general > 0:
            gen_pool = list(general_samples)
            rng.shuffle(gen_pool)
            if n_general <= len(gen_pool):
                chosen_gen = gen_pool[:n_general]
            else:
                chosen_gen = [rng.choice(gen_pool) for _ in range(n_general)]

        combined = chosen_dom + chosen_gen
        rng.shuffle(combined)
        epoch_batches.append(combined)

    return epoch_batches
