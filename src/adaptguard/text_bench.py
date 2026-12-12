"""End-to-end NLP text continual-learning benchmark connecting curation to PyTorch LoRA."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader, TensorDataset

from adaptguard.data_curation import (
    CurationConfig,
    CurationReport,
    DataSample,
    curate_dataset,
    mix_domain_and_general,
)
from adaptguard.forgetting_bench import DualHeadLoRANet

GENERAL_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "algorithms": [
        ("How does binary search achieve logarithmic time?", "Binary search halves the sorted search interval each step, giving O(log n) worst-case comparisons."),
        ("When should you prefer merge sort over quicksort?", "Merge sort guarantees O(n log n) worst-case time and stability, making it ideal for linked lists or external sorting."),
        ("Explain dynamic programming memoization vs tabulation.", "Memoization caches recursive subproblem results top-down, whereas tabulation fills a table iteratively bottom-up."),
        ("Why does Dijkstra fail with negative edge weights?", "Dijkstra assumes greedy finalized distances never decrease, which negative edges can violate later in traversal."),
    ],
    "databases": [
        ("What does B-Tree indexing optimize in relational databases?", "B-Tree indexes keep keys sorted in balanced pages, accelerating range queries and equality lookups in O(log n)."),
        ("Explain ACID atomicity and isolation.", "Atomicity ensures a transaction commits all-or-nothing, while isolation prevents concurrent transactions from observing partial writes."),
        ("When is write-ahead logging used in Postgres?", "Write-ahead logging records changes sequentially before dirty pages flush, enabling crash recovery and replication."),
        ("Why normalize tables to third normal form?", "Third normal form removes transitive dependencies so non-key attributes depend solely on the primary key."),
    ],
    "networking": [
        ("How does TCP congestion control avoid collapse?", "TCP uses slow start, congestion avoidance, and multiplicative decrease on packet loss or ECN signals."),
        ("What is the role of DNS recursive resolvers?", "Recursive resolvers query root, TLD, and authoritative nameservers to return the final IP record to clients."),
        ("Explain TLS 1.3 handshake latency improvements.", "TLS 1.3 completes key exchange and authentication in a single round-trip using ephemeral Diffie-Hellman."),
        ("Why use HTTP/2 multiplexing over HTTP/1.1?", "HTTP/2 interleaves multiple logical streams over one TCP connection, eliminating head-of-line blocking at the HTTP layer."),
    ],
    "os": [
        ("How does virtual memory page translation work?", "The MMU and TLB translate virtual page numbers to physical frames using multi-level page tables."),
        ("Compare mutex locks and semaphores.", "A mutex enforces single-owner mutual exclusion, while a semaphore maintains a counter for signaling or bounded resource pools."),
        ("What causes context-switch overhead in threads?", "Saving registers, updating kernel scheduling state, and flushing or warming CPU caches and TLB entries."),
        ("Explain copy-on-write during process fork.", "Fork shares read-only memory pages between parent and child until either writes, triggering a private page copy."),
    ],
    "security": [
        ("How does salted password hashing stop rainbow tables?", "A unique random salt per user ensures identical passwords produce different digests, defeating precomputed lookup tables."),
        ("What is Cross-Site Request Forgery mitigation?", "Anti-CSRF tokens and SameSite cookies verify that state-changing requests originate from the trusted site."),
        ("Explain public-key digital signatures.", "The sender signs a message digest with their private key, and anyone can verify authenticity using the public key."),
        ("Why enforce principle of least privilege?", "Granting only minimal required permissions limits blast radius if credentials or services are compromised."),
    ],
    "math_logic": [
        ("What does Bayes theorem compute in inference?", "Bayes theorem updates prior probability with likelihood evidence to produce a normalized posterior probability."),
        ("Explain eigenvalues in linear transformations.", "Eigenvectors keep their direction under a linear map, scaled solely by their corresponding eigenvalue."),
        ("Why is gradient descent sensitive to learning rate?", "Too large a step overshoots minima and diverges, while too small a step converges slowly or stalls."),
        ("What is the bias-variance trade-off?", "Simple models underfit with high bias, whereas overly flexible models overfit training noise with high variance."),
    ],
}

DOMAIN_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "kubernetes": [
        ("How do you configure HorizontalPodAutoscaler in Kubernetes?", "Define targetCPUUtilizationPercentage or custom metrics in an HPA manifest to scale replica counts dynamically."),
        ("What is the difference between Liveness and Readiness probes?", "Readiness probes remove unready pods from Service endpoints, whereas Liveness probes restart deadlocked containers."),
        ("How do NetworkPolicies restrict pod traffic?", "NetworkPolicies use podSelector and namespaceSelector rules to whitelist ingress and egress CIDR or port flows."),
        ("Why use StatefulSets for distributed storage?", "StatefulSets provide stable ordinal network identities and persistent volume claims across pod rescheduling."),
    ],
    "cloud_iam": [
        ("How do IAM assume-role policies enable cross-account access?", "A trust policy grants sts:AssumeRole to an external principal, issuing short-lived temporary security credentials."),
        ("Why prefer IAM roles over static access keys?", "IAM roles rotate temporary credentials automatically via metadata services, eliminating hardcoded secret leakage."),
        ("Explain S3 bucket policy vs IAM user policy.", "Bucket policies attach directly to the storage resource for cross-account rules, while IAM policies govern identities."),
        ("How does KMS envelope encryption protect data?", "KMS encrypts a plaintext data key into a ciphertext key stored alongside the encrypted payload."),
    ],
    "terraform": [
        ("Why store Terraform state remotely with locking?", "Remote state backends like S3 with DynamoDB locking prevent concurrent applies from corrupting infrastructure state."),
        ("What does terraform plan verify before apply?", "Plan computes a directed acyclic graph diff between configuration files, state, and live cloud APIs."),
        ("How do Terraform modules improve IaC reuse?", "Modules encapsulate parameterizable resource groups with explicit input variables and output attributes."),
        ("When should you use count vs for_each in HCL?", "Prefer for_each over count for map or set resources so removing one item does not shift list indices."),
    ],
    "cicd": [
        ("How do OIDC tokens secure GitHub Actions cloud deploys?", "OIDC federation exchanges a short-lived workflow JWT for cloud role credentials without storing long-lived secrets."),
        ("Why cache dependency layers in container builds?", "Ordering stable base and package install layers before source copy maximizes Docker build cache hits."),
        ("Explain canary deployments vs blue-green rollouts.", "Canary shifts a small traffic percentage to the new version first, while blue-green swaps all traffic between environments."),
        ("What should a pull-request CI gate enforce?", "Automated unit tests, static linting, type checks, and security dependency scans before merge."),
    ],
    "observability": [
        ("How do distributed traces correlate microservice latency?", "Propagated traceparent headers link child spans across services under one trace ID to pinpoint bottlenecks."),
        ("What are the four golden signals of SRE monitoring?", "Latency, traffic, errors, and saturation capture user-facing health and capacity headroom."),
        ("Why use structured JSON logging in cloud workloads?", "Structured JSON fields allow log aggregators to index request IDs, status codes, and latency without regex parsing."),
        ("Explain Prometheus histogram quantiles vs summaries.", "Histograms aggregate bucket counters server-side across instances, enabling accurate fleet-wide p95/p99 quantiles."),
    ],
    "post_training": [
        ("How does LoRA reduce fine-tuning GPU memory?", "LoRA freezes base weights and optimizes small rank-r adapter matrices, cutting optimizer state memory drastically."),
        ("Why mix general replay rows during domain SFT?", "Interleaving general instruction rows prevents domain gradients from overwriting broad reasoning capabilities."),
        ("Compare SFT and DPO in model alignment.", "SFT maximizes likelihood on target completions, whereas DPO optimizes relative preference margins over chosen vs rejected pairs."),
        ("How does n-gram deduplication improve post-training?", "Removing near-duplicate templates prevents overfitting to repetitive phrasing and improves generalization win rates."),
    ],
}

GENERAL_CLASSES = sorted(GENERAL_TEMPLATES.keys())
DOMAIN_CLASSES = sorted(DOMAIN_TEMPLATES.keys())


def _expand_corpus(
    templates: dict[str, list[tuple[str, str]]],
    classes: list[str],
    n_samples: int,
    seed: int,
    domain_tag: str,
    inject_corruption: bool = False,
) -> tuple[list[DataSample], list[int]]:
    rng = random.Random(seed)
    contexts = [
        "in production cloud clusters",
        "for high-throughput microservices",
        "under strict latency budgets",
        "in multi-region deployments",
        "for automated CI/CD pipelines",
        "with minimal operational overhead",
    ]
    samples: list[DataSample] = []
    labels: list[int] = []

    for i in range(n_samples):
        cls_idx = i % len(classes)
        cls_name = classes[cls_idx]
        p_base, c_base = rng.choice(templates[cls_name])
        ctx = rng.choice(contexts)
        prompt = f"{p_base} (Context: {ctx} #{i % 7})"
        completion = f"{c_base} Applied {ctx}."

        if inject_corruption:
            r = rng.random()
            if r < 0.14 and len(samples) > 0:
                # Exact or near duplicate
                dup = rng.choice(samples)
                prompt = dup.prompt
                completion = dup.completion
            elif r < 0.24:
                # Low-quality / echo or short noise
                prompt = "help?"
                completion = "ok"
            elif r < 0.34:
                # Noisy / wrong-class completion
                wrong_cls = rng.choice([c for c in classes if c != cls_name])
                _, wrong_c = rng.choice(templates[wrong_cls])
                completion = wrong_c

        samples.append(
            DataSample(
                sample_id=f"{domain_tag}_{i}",
                prompt=prompt,
                completion=completion,
                domain=cls_name,
            )
        )
        labels.append(cls_idx)

    return samples, labels


@dataclass(frozen=True)
class TextBenchResult:
    """Measured metrics from the end-to-end text curation + LoRA benchmark."""

    seed: int
    curation_mode: str
    general_ratio: float
    schedule: str
    lora_r: int
    raw_domain_count: int
    curated_domain_count: int
    base_general_acc: float
    post_general_acc: float
    post_domain_acc: float
    forgetting_delta: float
    harmonic_score: float


def run_text_benchmark(
    seed: int = 42,
    curation_mode: Literal["curated", "raw"] = "curated",
    general_ratio: float = 0.40,
    schedule: Literal["static", "curriculum"] = "static",
    lora_r: int = 16,
) -> tuple[TextBenchResult, CurationReport | None]:
    """Run end-to-end text curation -> TF-IDF -> PyTorch LoRA continual benchmark."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    gen_tr_samples, gen_tr_y = _expand_corpus(GENERAL_TEMPLATES, GENERAL_CLASSES, 480, seed, "gen_tr")
    gen_te_samples, gen_te_y = _expand_corpus(GENERAL_TEMPLATES, GENERAL_CLASSES, 240, seed + 1, "gen_te")
    dom_tr_raw, dom_tr_y_raw = _expand_corpus(
        DOMAIN_TEMPLATES, DOMAIN_CLASSES, 480, seed + 2, "dom_tr", inject_corruption=True
    )
    dom_te_samples, dom_te_y = _expand_corpus(DOMAIN_TEMPLATES, DOMAIN_CLASSES, 240, seed + 3, "dom_te")

    report: CurationReport | None = None
    if curation_mode == "curated":
        eval_prompts = [s.prompt for s in dom_te_samples]
        dom_tr_samples, report = curate_dataset(
            dom_tr_raw,
            CurationConfig(jaccard_dedup_threshold=0.82, min_quality_score=0.35),
            eval_prompts=eval_prompts,
        )
        id_to_label = {s.sample_id: y for s, y in zip(dom_tr_raw, dom_tr_y_raw)}
        dom_tr_y = [id_to_label[s.sample_id] for s in dom_tr_samples]
    else:
        dom_tr_samples = dom_tr_raw
        dom_tr_y = dom_tr_y_raw

    # Fit TF-IDF on training text only (no test leakage)
    train_texts = [f"{s.prompt} {s.completion}" for s in (gen_tr_samples + dom_tr_samples)]
    vectorizer = TfidfVectorizer(max_features=256, ngram_range=(1, 2), sublinear_tf=True)
    vectorizer.fit(train_texts)

    def _vec(samples: list[DataSample]) -> torch.Tensor:
        mat = vectorizer.transform([f"{s.prompt} {s.completion}" for s in samples]).toarray()
        return torch.tensor(mat, dtype=torch.float32)

    x_gen_tr = _vec(gen_tr_samples)
    y_gen_tr = torch.tensor(gen_tr_y, dtype=torch.long)
    x_gen_te = _vec(gen_te_samples)
    y_gen_te = torch.tensor(gen_te_y, dtype=torch.long)

    x_dom_tr = _vec(dom_tr_samples)
    y_dom_tr = torch.tensor(dom_tr_y, dtype=torch.long)
    x_dom_te = _vec(dom_te_samples)
    y_dom_te = torch.tensor(dom_te_y, dtype=torch.long)

    model = DualHeadLoRANet(
        input_dim=x_gen_tr.shape[1],
        hidden_dim=64,
        num_general_classes=len(GENERAL_CLASSES),
        num_domain_classes=len(DOMAIN_CLASSES),
        lora_r=lora_r,
        lora_alpha=2 * lora_r,
    )

    # Phase 1: Base pre-training on general text
    opt_base = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    gen_loader = DataLoader(TensorDataset(x_gen_tr, y_gen_tr), batch_size=32, shuffle=True)
    model.train()
    for _ in range(10):
        for bx, by in gen_loader:
            opt_base.zero_grad()
            loss = F.cross_entropy(model.forward_general(bx), by)
            loss.backward()
            opt_base.step()

    model.eval()
    with torch.no_grad():
        base_gen_acc = float((model.forward_general(x_gen_te).argmax(-1) == y_gen_te).float().mean().item())

    # Phase 2: LoRA post-training with curated/raw domain + general replay
    model.freeze_backbone_for_lora()
    opt_adapt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=5e-3, weight_decay=1e-4
    )

    # Use mix_domain_and_general directly to build epoch schedules
    epoch_batches = mix_domain_and_general(
        dom_tr_samples,
        gen_tr_samples,
        general_ratio=general_ratio,
        total_budget=len(dom_tr_samples),
        schedule=schedule,
        num_epochs=12,
        seed=seed,
    )
    dom_id_map = {s.sample_id: i for i, s in enumerate(dom_tr_samples)}
    gen_id_map = {s.sample_id: i for i, s in enumerate(gen_tr_samples)}

    model.train()
    for batch in epoch_batches:
        d_indices = [dom_id_map[s.sample_id] for s in batch if s.sample_id in dom_id_map]
        g_indices = [gen_id_map[s.sample_id] for s in batch if s.sample_id in gen_id_map]
        steps = max(1, math.ceil(len(d_indices) / 32))
        for step in range(steps):
            opt_adapt.zero_grad()
            d_sl = d_indices[step * 32 : (step + 1) * 32]
            loss = F.cross_entropy(model.forward_domain(x_dom_tr[d_sl]), y_dom_tr[d_sl])
            if g_indices:
                g_start = (step * 32) % len(g_indices)
                g_sl = g_indices[g_start : g_start + 32]
                if g_sl:
                    loss = loss + F.cross_entropy(model.forward_general(x_gen_tr[g_sl]), y_gen_tr[g_sl])
            loss.backward()
            opt_adapt.step()

    model.eval()
    with torch.no_grad():
        post_gen_acc = float((model.forward_general(x_gen_te).argmax(-1) == y_gen_te).float().mean().item())
        post_dom_acc = float((model.forward_domain(x_dom_te).argmax(-1) == y_dom_te).float().mean().item())

    forgetting_delta = base_gen_acc - post_gen_acc
    denom = post_gen_acc + post_dom_acc
    harmonic = (2.0 * post_gen_acc * post_dom_acc / denom) if denom > 0 else 0.0

    return (
        TextBenchResult(
            seed=seed,
            curation_mode=curation_mode,
            general_ratio=general_ratio,
            schedule=schedule,
            lora_r=lora_r,
            raw_domain_count=len(dom_tr_raw),
            curated_domain_count=len(dom_tr_samples),
            base_general_acc=base_gen_acc,
            post_general_acc=post_gen_acc,
            post_domain_acc=post_dom_acc,
            forgetting_delta=forgetting_delta,
            harmonic_score=harmonic,
        ),
        report,
    )
