🚀 **3SVK Season 4 Workspace — Team shivangsaxena1011 (Power Rangers)**

Welcome to the official project repository for **Team Power Rangers (`shivangsaxena1011`, ID: 24)** in the **3SVK National Research & Cloud Innovation Challenge Season 4 (Powered by Adaption Labs)**.

* **Team Roster & Details**
  * **Team Name / ID:** Power Rangers / `shivangsaxena1011` (ID: 24)
  * **Team Leader:** Shivang Saxena (Oriental Institute of Science and Technology (OIST), Bhopal) — [GitHub Profile](https://github.com/shivangsaxena1011)

---

## Project: AdaptGuard
**Budget-Aware Data Curation and Replay Scheduling for Catastrophic Forgetting Mitigation in Automated Post-Training**

AdaptGuard pairs deterministic data curation (SHA-256 exact dedup, 3-gram Jaccard near-dedup, lexical quality filtering, and eval-leakage guarding) with static and curriculum-annealed domain-general replay scheduling, integrating directly with **Adaption Labs' Adaptive Data & AutoScientist** APIs.

![AdaptGuard Architecture](assets/architecture.svg)

### Key Empirical Findings (48 PyTorch LoRA Runs, 3 Seeds)
* **Forgetting Collapse at 0% Replay:** General accuracy drops from **72.83%** to **41.25%** ($\Delta_{\text{forget}} = 31.58$ pp).
* **Optimal Replay Zone (30%–40%):** Static replay at **30%–40%** recovers general accuracy to **71.25%–71.79%** ($\Delta_{\text{forget}} = 1.04$–$1.58$ pp) while achieving **87.42%** domain accuracy and **78.64%** peak harmonic score.
* **Data Curation Gain:** Filtering near-duplicates and noisy labels adds **+1.71 pp** domain accuracy and **+1.30 pp** harmonic score at 40% replay.
* **LoRA Rank Sweet Spot:** `lora_r = 16` (`lora_alpha = 32`) achieves the best harmonic trade-off (**78.50%**), outperforming `r = 4`, `8`, and `32`.

---

## 📦 Repository Structure
* [`paper.md`](paper.md) — Full research paper with methodology, experimental setup, and ablation tables
* [`src/adaptguard/`](src/adaptguard/) — Core Python package:
  * `data_curation.py` — Quality filtering, exact/near deduplication, leakage guard, and static/curriculum replay mixing
  * `adaption_bridge.py` — Adaption Labs SDK integration (`datasets.adapt`, `autoscientist.create`, `estimate=True` & offline dry-run mode)
  * `forgetting_bench.py` — PyTorch `LoRALinear` & `DualHeadLoRANet` continual-learning benchmark
  * `text_bench.py` — End-to-end NLP text curation $\rightarrow$ TF-IDF $\rightarrow$ PyTorch LoRA benchmark
  * `cli.py` — CLI for `curate`, `autoscientist-plan`, and `benchmark`
* [`src/demo_server.py`](src/demo_server.py) & [`assets/demo.html`](assets/demo.html) — Zero-dependency interactive web explorer for replay ratios, curation audits, and AutoScientist payloads
* [`src/run_experiments.py`](src/run_experiments.py) — Reproducible 48 subspace + 15 NLP text benchmark suite & figure generator
* [`src/notebooks/adaptguard_walkthrough.ipynb`](src/notebooks/adaptguard_walkthrough.ipynb) — Interactive Jupyter walkthrough
* [`tests/`](tests/) — `pytest` unit tests (5/5 passing) for curation, Adaption payloads, forgetting benchmark, and NLP text pipeline
* [`assets/`](assets/) — Architecture diagram (`architecture.svg`), interactive demo (`demo.html`), and empirical plots (`forgetting_tradeoff.png`, `ablation_lora_curation.png`, `text_nlp_benchmark.png`)
* [`results/`](results/) — Raw CSVs (`experiment_results.csv`, `text_results.csv`) and aggregated JSONs (`summary.json`, `text_summary.json`)

---

## ⚡ Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit tests
python -m pytest -v

# 3. Reproduce all 48 subspace + 15 NLP text benchmark runs & regenerate plots
python src/run_experiments.py

# 4. Launch the interactive web demo
python src/demo_server.py

# 5. Generate an Adaption AutoScientist payload (dry-run offline or live with ADAPTION_API_KEY)
set PYTHONPATH=src
python -m adaptguard.cli autoscientist-plan --input data/curated.jsonl --domain-rows 20000 --general-rows 8000 --lora-r 16
```
