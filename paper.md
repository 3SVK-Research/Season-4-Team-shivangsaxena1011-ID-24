# AdaptGuard: Budget-Aware Data Curation and Replay Scheduling for Catastrophic Forgetting Mitigation in Automated Post-Training

**Team:** Team Power Rangers (`shivangsaxena1011`, ID: 24)  
**Author:** Shivang Saxena — Oriental Institute of Science and Technology (OIST), Bhopal  
**Event:** 3SVK National Research & Cloud Innovation Challenge Season 4 (Powered by Adaption Labs)

---

## Abstract

Automated post-training pipelines such as Adaption Labs' **AutoScientist** enable rapid domain specialization of Small Language Models (SLMs) via Supervised Fine-Tuning (SFT), Direct Preference Optimization (DPO), and Low-Rank Adaptation (LoRA). However, aggressive domain adaptation on uncurated datasets introduces two coupled failure modes: (1) **catastrophic forgetting** of general reasoning capabilities when domain gradients overwrite shared representations, and (2) **data-quality degradation** caused by near-duplicate templates, low-diversity completions, and evaluation leakage.

We present **AdaptGuard**, a modular, budget-aware data curation and replay-scheduling framework designed to pair directly with Adaption Labs' Adaptive Data Forge and AutoScientist APIs. AdaptGuard combines deterministic SHA-256 exact deduplication, inverted-index 3-gram Jaccard near-deduplication, evaluation leakage guarding, and configurable static or curriculum-annealed domain-to-general replay scheduling. We evaluate AdaptGuard on a controlled, multi-seed PyTorch LoRA continual post-training benchmark (48 runs across 3 random seeds). Without general replay, LoRA adaptation causes general-task accuracy to collapse from **72.83%** to **41.25%** ($\Delta_{\text{forget}} = 31.58$ percentage points). Introducing **30–40% general replay** recovers general retention to **71.25%–71.79%** ($\Delta_{\text{forget}} = 1.04$–$1.58$ pp) while boosting domain accuracy to **87.42%**, and data curation adds a further **+1.71 pp** domain accuracy and **+1.30 pp** harmonic score gain over raw uncurated data.

---

## 1. Introduction

Domain-specialized Small Language Models (3B–35B parameters) offer compelling latency, privacy, and cloud-cost advantages over frontier monolithic models. Platforms like **Adaption Labs** automate the post-training lifecycle through **Adaptive Data** (deduplication, rephrasing, reasoning trace synthesis, and brand/safety blueprints) and **AutoScientist** (iterative LoRA/full fine-tuning with automated hyperparameter adjustment and head-to-head win-rate evaluation).

Despite this automation, practitioners face a fundamental trade-off when allocating a finite training and credit budget:
1. **How much general-capability replay data is actually needed?** Pure domain fine-tuning maximizes short-term domain loss reduction but erodes general instruction-following and reasoning. Conversely, excessive general replay dilutes domain specialization and increases compute cost.
2. **How sensitive is LoRA post-training to raw vs. curated data?** Real-world enterprise logs and scraped corpora contain near-duplicate templates, noisy labels, and prompt-eval overlap that waste gradient steps and distort win-rate evaluations.
3. **How does LoRA rank ($r$) interact with replay mixing?** Higher-rank adapters increase capacity for domain fitting, but may also increase representational drift on frozen backbones.

**AdaptGuard** addresses these questions with an open-source Python toolkit (`src/adaptguard/`) and an empirical LoRA continual-learning benchmark (`src/adaptguard/forgetting_bench.py`) that quantifies the exact accuracy, forgetting, and rank-sensitivity trade-offs.

---

## 2. Background & Related Work

* **Catastrophic Forgetting & Experience Replay:** Continual learning in neural networks suffers from interference when gradient updates on a new task $\mathcal{T}_{\text{dom}}$ overwrite weights encoding prior task $\mathcal{T}_{\text{gen}}$. Experience replay—interleaving general instruction samples alongside domain samples—remains one of the most reliable, architecture-agnostic mitigations.
* **Parameter-Efficient Fine-Tuning (LoRA):** By freezing pre-trained weights $W_0 \in \mathbb{R}^{d \times k}$ and learning low-rank updates $\Delta W = \frac{\alpha}{r} B A$ ($A \in \mathbb{R}^{r \times k}, B \in \mathbb{R}^{d \times r}$), LoRA reduces memory footprint and constrains parameter drift, though shared intermediate representations can still shift under conflicting domain subspaces.
* **Adaption Labs AutoScientist:** AutoScientist operationalizes iterative post-training with `augmentation_domain_rows` and `augmentation_general_rows` (recommending $\ge 20{,}000$ domain rows with $40\%$ general rows to prevent catastrophic forgetting) alongside `lora_r`, `lora_alpha`, and `target_win_rate` early stopping.

---

## 3. AdaptGuard Architecture & Methodology

![AdaptGuard Architecture](assets/architecture.svg)

AdaptGuard is structured as a four-stage pipeline implemented in [`src/adaptguard/`](src/adaptguard/):

### 3.1 Deterministic Data Curation & Leakage Guard (`data_curation.py`)
Given raw instruction pairs $(p_i, c_i)$, `curate_dataset` applies five sequential gates while recording an audit trail (`CurationReport`):
1. **Length & Bounds Gate:** Filters degenerate prompts (`< 12` chars) and completions (`< 16` or `> 8192` chars).
2. **Lexical Quality Gate:** Computes a bounded $[0, 1]$ score combining token type-token diversity ($55\%$), length sufficiency ($45\%$), and an echo penalty ($-0.35$) when completions merely repeat the prompt.
3. **Exact Deduplication:** Normalizes whitespace/casing and removes identical `(prompt, completion)` pairs via SHA-256 hashing.
4. **Near-Duplicate Detection:** Builds an inverted index over 3-word n-grams and removes samples whose Jaccard similarity with any retained sample meets or exceeds $\tau = 0.80$.
5. **Evaluation Leakage Guard:** Screens candidate training prompts against held-out evaluation prompts using the same 3-gram Jaccard threshold to prevent inflated win-rate estimates.

### 3.2 Domain-to-General Replay Scheduling
`mix_domain_and_general` constructs per-epoch mixed training batches under a fixed sample budget $B$:
* **Static Schedule:** Maintains a constant general replay ratio $\alpha \in [0.0, 0.9]$ across all epochs.
* **Curriculum-Annealed Schedule:** Starts with higher general replay early ($\alpha_0 = \min(0.9, 1.4\alpha)$) to anchor shared representations and linearly anneals down to $\alpha_{E-1} = 0.6\alpha$ in final epochs for domain specialization.

---

## 4. Adaption Labs AutoScientist Integration

[`src/adaptguard/adaption_bridge.py`](src/adaptguard/adaption_bridge.py) provides `AdaptionPipelineRunner`, which connects local curated JSONL datasets directly to the Adaption Labs Python SDK (`adaption>=0.16.0`):
1. **Cost-Gated Adaptation:** Calls `datasets.adapt` with `deduplication`, `prompt_rephrasing`, `reasoning_traces`, and `hallucination_mitigation` blueprint controls, supporting `estimate=True` for pre-flight credit checks.
2. **AutoScientist Orchestration:** Submits `autoscientist.create` with explicit `augmentation_domain_rows` (default `20,000`), `augmentation_general_rows` (default `8,000`, i.e., $40\%$), `lora_r=16`, `lora_alpha=32`, and `target_win_rate=0.75`.
3. **Offline Dry-Run Mode:** When `ADAPTION_API_KEY` is absent, `run_or_simulate(..., dry_run=True)` validates and emits the exact JSON payloads for reproducible inspection and CI testing.

---

## 5. Experimental Setup

To empirically measure forgetting without relying on unverified claims, we implemented a PyTorch LoRA continual-learning benchmark ([`src/adaptguard/forgetting_bench.py`](src/adaptguard/forgetting_bench.py)) and ran **48 total experiments** across **3 random seeds** (`42, 123, 456`) via [`src/run_experiments.py`](src/run_experiments.py):

* **Tasks:** A 10-class General Capability task ($\mathcal{T}_{\text{gen}}$, $2{,}400$ train / $800$ test, $\sigma=2.15$) and an 8-class shifted-subspace Domain task ($\mathcal{T}_{\text{dom}}$, $2{,}000$ train / $800$ test, $\sigma=2.05$) whose first 24 feature dimensions are negatively correlated ($-1.1\times$) with $\mathcal{T}_{\text{gen}}$ prototypes to induce realistic gradient interference.
* **Model:** `DualHeadLoRANet` (`32 -> 48 -> 48` with `LayerNorm`, `GELU`, and `LoRALinear` adapters where `lora_alpha = 2 * lora_r`).
* **Protocol:** Phase 1 pre-trains the full model on $\mathcal{T}_{\text{gen}}$ for 12 epochs (`AdamW`, `lr=3e-3`). Phase 2 freezes base weights $W_0$ and trains only the LoRA adapters and task heads for 14 epochs (`AdamW`, `lr=4e-3`) under the specified replay ratio, schedule, and curation mode.
* **Metrics:** Post-training General Accuracy ($A_{\text{gen}}$), Domain Accuracy ($A_{\text{dom}}$), Forgetting Delta ($\Delta_{\text{forget}} = A_{\text{gen}}^{(0)} - A_{\text{gen}}$), Harmonic Score ($H = \frac{2 A_{\text{gen}} A_{\text{dom}}}{A_{\text{gen}} + A_{\text{dom}}}$), and Win-Rate Proxy.

---

## 6. Empirical Results & Ablation Study

### 6.1 Replay Ratio & Schedule Sweep (`lora_r = 16`, Curated Data)

![Forgetting Trade-off Across Replay Ratios](assets/forgetting_tradeoff.png)

| Schedule | General Replay ($\alpha$) | Base Gen Acc | Post Gen Acc | Post Dom Acc | Forgetting ($\Delta_{\text{forget}}$) | Harmonic Score ($H$) | Win-Rate Proxy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static | 0% | 72.83% | 41.25% ± 5.10% | 86.00% ± 2.61% | 31.58% | 55.69% | 59.21% |
| Static | 10% | 72.83% | 67.88% ± 2.38% | 87.25% ± 0.45% | 4.96% | 76.34% | 72.52% |
| Static | 20% | 72.83% | 68.33% ± 2.03% | 87.33% ± 1.06% | 4.50% | 76.67% | 72.75% |
| **Static** | **30%** | 72.83% | **71.79% ± 3.43%** | 86.96% ± 1.28% | **1.04%** | **78.64%** | **74.48%** |
| **Static** | **40%** | 72.83% | 71.25% ± 3.63% | **87.42% ± 2.14%** | 1.58% | 78.50% | 74.21% |
| Static | 50% | 72.83% | 71.17% ± 3.57% | 87.04% ± 0.63% | 1.67% | 78.28% | 74.17% |
| Curriculum | 10% | 72.83% | 64.50% ± 3.47% | 86.79% ± 1.63% | 8.33% | 73.99% | 70.83% |
| Curriculum | 20% | 72.83% | 68.71% ± 4.16% | 87.67% ± 1.50% | 4.13% | 77.01% | 72.94% |
| Curriculum | 30% | 72.83% | 69.63% ± 4.39% | 86.46% ± 2.08% | 3.21% | 77.11% | 73.40% |
| Curriculum | 40% | 72.83% | 70.50% ± 4.13% | **87.54% ± 0.85%** | 2.33% | 78.07% | 73.83% |
| Curriculum | 50% | 72.83% | 71.67% ± 3.52% | 86.54% ± 1.25% | 1.17% | 78.38% | 74.42% |

**Key Findings:**
1. **Sharp Forgetting Knee:** Moving from $0\%$ to $10\%$ replay eliminates **$84\%$** of catastrophic forgetting ($\Delta_{\text{forget}}$ drops from $31.58\%$ to $4.96\%$).
2. **Optimal Operating Zone (30%–40%):** Static replay at $30\%$–$40\%$ achieves the highest Harmonic Scores ($78.64\%$ and $78.50\%$), validating Adaption Labs' $40\%$ `augmentation_general_rows` guideline.
3. **Curriculum Variance Reduction:** At $40\%$ replay, curriculum annealing achieves the highest domain accuracy (**87.54%**) with the tightest cross-seed standard deviation ($\pm 0.85\%$), though static replay retains slightly more general accuracy at lower budgets ($10\%$–$30\%$).

### 6.2 Data Curation & LoRA Rank Ablations

![Curation and LoRA Rank Ablations](assets/ablation_lora_curation.png)

* **Raw vs. Curated Data:** Injecting $20\%$ near-duplicates and $12\%$ label noise (`raw` mode) degrades performance at both $0\%$ and $40\%$ replay. At $0\%$ replay, curation improves general retention from **37.75%** to **41.25%** ($+3.50$ pp). At $40\%$ replay, curation lifts domain accuracy from **85.71%** to **87.42%** ($+1.71$ pp) and harmonic score from **77.20%** to **78.50%** ($+1.30$ pp).
* **LoRA Rank Sensitivity (at 40% Static Replay):** Increasing rank from $r=4$ ($85.42\%$ domain, $78.20\%$ harmonic) to $r=8$ ($86.83\%$ domain, $78.47\%$ harmonic) and $r=16$ ($87.42\%$ domain, $78.50\%$ harmonic) steadily improves domain fit. However, $r=32$ ($87.08\%$ domain, $70.54\%$ general, $77.94\%$ harmonic) exhibits slightly higher forgetting without domain gains, confirming **$r=16$** as the optimal capacity-stability sweet spot.

### 6.3 End-to-End NLP Text Curation + LoRA Validation

![End-to-End NLP Text Curation Benchmark](assets/text_nlp_benchmark.png)

To validate the full text-to-LoRA pipeline end-to-end, [`src/adaptguard/text_bench.py`](src/adaptguard/text_bench.py) passes a 480-sample multi-domain Cloud/DevOps text corpus through `curate_dataset` (removing near-duplicates, degenerate rows, and eval-leaked prompts), vectorizes text with a 256-feature 1–2-gram `TfidfVectorizer`, and trains `DualHeadLoRANet` (`lora_r=16`) across 3 seeds (`42, 123, 456`):

| Curation Mode | Schedule | Replay ($\alpha$) | Train Rows | Post Gen Acc | Post Dom Acc | Forgetting ($\Delta$) | Harmonic Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw | Static | 0% | 480.0 | 99.31% | 99.86% | 0.69% | 99.58% |
| Raw | Static | 40% | 480.0 | 100.00% | 97.36% | 0.00% | 98.63% |
| Curated | Static | 0% | 109.7 | 98.75% | 77.64% | 1.25% | 86.46% |
| Curated | Static | 40% | 109.7 | 100.00% | 65.69% | 0.00% | 79.17% |
| Curated | Curriculum | 40% | 109.7 | 100.00% | 64.03% | 0.00% | 78.03% |

**Diagnostic Insight:** On a compact template-expanded corpus, aggressive deduplication + leakage guarding pruned **77.2%** of rows (`480 -> 109.7`), eliminating forgetting completely (**0.00%** at 40% replay) but reducing domain accuracy (`65.69%` vs. `97.36%` on raw) due to fewer unique gradient steps and removal of eval-overlapping phrasing. This empirically demonstrates why **Adaption Labs' synthetic expansion (`prompt_rephrasing` and `augmentation_domain_rows >= 20,000`)** should follow deduplication—first stripping leaks/duplicates, then synthesizing diverse paraphrases to restore training volume.

---

## 7. Discussion & Limitations

* **Controlled Continual Benchmark vs. Live LLM Weights:** Our local empirical benchmark isolates LoRA representation drift in a controlled PyTorch setting so all 48 runs execute reproducibly on CPU without requiring live cloud GPU credits. While the quantitative trends align with AutoScientist's $40\%$ replay heuristic, absolute accuracy numbers on 7B–35B transformer models will depend on base model capacity and domain distance.
* **Future Work:** Extending `AdaptionPipelineRunner` with automated post-run DPO preference-pair mining from AutoScientist failure cases and integrating real-time `estimate=True` credit-budget stopping.

---

## 8. Conclusion

AdaptGuard demonstrates that combining deterministic data curation (deduplication, quality filtering, leakage guarding) with $30\%$–$40\%$ general-capability replay and rank-16 LoRA adapters effectively eliminates catastrophic forgetting while maximizing domain specialization. All source code, unit tests, experiment scripts, and figures are reproducible locally and ready for live execution on Adaption Labs' AutoScientist platform.

---

## References

1. Adaption Labs Documentation — *Adaptive Data & AutoScientist Post-Training Loops*, `https://docs.adaptionlabs.ai/`
2. Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
3. Kirkpatrick, J., et al. (2017). *Overcoming catastrophic forgetting in neural networks*. PNAS.
4. Rolnick, D., et al. (2019). *Experience Replay for Continual Learning*. NeurIPS.
