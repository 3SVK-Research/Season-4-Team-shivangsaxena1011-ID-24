"""PyTorch LoRA continual post-training benchmark for catastrophic forgetting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class LoRALinear(nn.Module):
    """Linear layer with frozen base weights and trainable low-rank adapters."""

    def __init__(self, in_features: int, out_features: int, r: int = 16, alpha: int = 32) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        self.r = r
        self.scaling = alpha / max(1, r)
        if r > 0:
            self.lora_a = nn.Parameter(torch.empty(r, in_features))
            self.lora_b = nn.Parameter(torch.zeros(out_features, r))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    def freeze_base(self) -> None:
        """Freeze base weight and bias for parameter-efficient post-training."""
        for param in self.base.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.r > 0 and self.lora_a is not None and self.lora_b is not None:
            out = out + (x @ self.lora_a.t() @ self.lora_b.t()) * self.scaling
        return out


class DualHeadLoRANet(nn.Module):
    """Shared representation network with LoRA adapter and general/domain heads."""

    def __init__(
        self,
        input_dim: int = 32,
        hidden_dim: int = 48,
        num_general_classes: int = 10,
        num_domain_classes: int = 8,
        lora_r: int = 16,
        lora_alpha: int = 32,
    ) -> None:
        super().__init__()
        self.encoder_in = LoRALinear(input_dim, hidden_dim, r=lora_r, alpha=lora_alpha)
        self.norm = nn.LayerNorm(hidden_dim)
        self.encoder_mid = LoRALinear(hidden_dim, hidden_dim, r=lora_r, alpha=lora_alpha)
        self.general_head = nn.Linear(hidden_dim, num_general_classes)
        self.domain_head = nn.Linear(hidden_dim, num_domain_classes)

    def freeze_backbone_for_lora(self) -> None:
        """Freeze base linear layers while keeping LoRA adapters & heads trainable."""
        self.encoder_in.freeze_base()
        self.encoder_mid.freeze_base()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm(self.encoder_in(x)))
        return F.gelu(self.encoder_mid(h))

    def forward_general(self, x: torch.Tensor) -> torch.Tensor:
        return self.general_head(self.encode(x))

    def forward_domain(self, x: torch.Tensor) -> torch.Tensor:
        return self.domain_head(self.encode(x))


@dataclass(frozen=True)
class BenchmarkResult:
    """Measured evaluation metrics for a single post-training run."""

    seed: int
    general_ratio: float
    schedule: str
    curation_mode: str
    lora_r: int
    base_general_acc: float
    base_domain_acc: float
    post_general_acc: float
    post_domain_acc: float
    forgetting_delta: float
    harmonic_score: float
    win_rate_proxy: float


def generate_continual_tasks(
    seed: int = 42,
    n_gen_train: int = 2400,
    n_gen_test: int = 800,
    n_dom_train: int = 2000,
    n_dom_test: int = 800,
    input_dim: int = 32,
    corrupt_domain: bool = False,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Generate general and shifted-subspace domain classification tasks."""
    rng = np.random.default_rng(seed)

    def _make_task(
        n_samples: int, n_classes: int, prototypes: np.ndarray, noise_std: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        labels = rng.integers(0, n_classes, size=n_samples)
        feats = prototypes[labels] + rng.normal(0.0, noise_std, size=(n_samples, input_dim))
        return torch.tensor(feats, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)

    gen_proto = rng.normal(0.0, 1.0, size=(10, input_dim))
    # Domain prototypes share a rotated/conflicting subspace to induce forgetting
    dom_proto = rng.normal(0.0, 1.0, size=(8, input_dim))
    dom_proto[:, :24] = -1.1 * gen_proto[:8, :24] + 0.35 * dom_proto[:, :24]

    x_gen_tr, y_gen_tr = _make_task(n_gen_train, 10, gen_proto, noise_std=2.15)
    x_gen_te, y_gen_te = _make_task(n_gen_test, 10, gen_proto, noise_std=2.15)
    x_dom_tr, y_dom_tr = _make_task(n_dom_train, 8, dom_proto, noise_std=2.05)
    x_dom_te, y_dom_te = _make_task(n_dom_test, 8, dom_proto, noise_std=2.05)

    if corrupt_domain:
        # Inject 20% near-duplicate samples and 12% label noise to model uncurated data
        n_dup = int(0.20 * n_dom_train)
        n_noise = int(0.12 * n_dom_train)
        dup_idx = rng.integers(0, n_dom_train - n_dup, size=n_dup)
        x_dom_tr[:n_dup] = x_dom_tr[dup_idx] + 0.02 * torch.randn_like(x_dom_tr[:n_dup])
        y_dom_tr[:n_dup] = y_dom_tr[dup_idx]
        noise_idx = rng.choice(n_dom_train, size=n_noise, replace=False)
        y_dom_tr[noise_idx] = torch.tensor(rng.integers(0, 8, size=n_noise), dtype=torch.long)

    return {
        "gen_train": (x_gen_tr, y_gen_tr),
        "gen_test": (x_gen_te, y_gen_te),
        "dom_train": (x_dom_tr, y_dom_tr),
        "dom_test": (x_dom_te, y_dom_te),
    }


@torch.no_grad()
def _eval_accuracy(model: DualHeadLoRANet, x: torch.Tensor, y: torch.Tensor, head: str) -> float:
    model.eval()
    logits = model.forward_general(x) if head == "general" else model.forward_domain(x)
    preds = logits.argmax(dim=-1)
    return float((preds == y).float().mean().item())


def run_single_benchmark(
    seed: int = 42,
    general_ratio: float = 0.40,
    schedule: Literal["static", "curriculum"] = "static",
    curation_mode: Literal["curated", "raw"] = "curated",
    lora_r: int = 16,
    base_epochs: int = 12,
    adapt_epochs: int = 14,
    batch_size: int = 64,
    lr_base: float = 3e-3,
    lr_adapt: float = 4e-3,
) -> BenchmarkResult:
    """Train base model on general task, then LoRA-adapt with replay mixing."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    tasks = generate_continual_tasks(seed=seed, corrupt_domain=(curation_mode == "raw"))
    x_gen_tr, y_gen_tr = tasks["gen_train"]
    x_gen_te, y_gen_te = tasks["gen_test"]
    x_dom_tr, y_dom_tr = tasks["dom_train"]
    x_dom_te, y_dom_te = tasks["dom_test"]

    model = DualHeadLoRANet(lora_r=lora_r, lora_alpha=2 * lora_r)

    # Phase 1: Base Pre-Training on General Task
    opt_base = torch.optim.AdamW(model.parameters(), lr=lr_base, weight_decay=1e-4)
    gen_loader = DataLoader(TensorDataset(x_gen_tr, y_gen_tr), batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(base_epochs):
        for bx, by in gen_loader:
            opt_base.zero_grad()
            loss = F.cross_entropy(model.forward_general(bx), by)
            loss.backward()
            opt_base.step()

    base_gen_acc = _eval_accuracy(model, x_gen_te, y_gen_te, "general")
    base_dom_acc = _eval_accuracy(model, x_dom_te, y_dom_te, "domain")

    # Phase 2: LoRA Post-Training with Domain + General Replay Mixing
    model.freeze_backbone_for_lora()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt_adapt = torch.optim.AdamW(trainable, lr=lr_adapt, weight_decay=1e-4)

    n_dom = len(x_dom_tr)
    n_gen = len(x_gen_tr)
    rng = np.random.default_rng(seed + 100)

    model.train()
    for epoch in range(adapt_epochs):
        if schedule == "static" or adapt_epochs == 1:
            alpha = general_ratio
        else:
            progress = epoch / (adapt_epochs - 1)
            alpha = max(0.0, min(0.9, general_ratio * (1.4 - 0.8 * progress)))

        n_gen_mix = int(round(n_dom * alpha))
        n_dom_mix = max(1, n_dom - n_gen_mix)

        dom_idx = rng.choice(n_dom, size=n_dom_mix, replace=False)
        gen_idx = rng.choice(n_gen, size=n_gen_mix, replace=(n_gen_mix > n_gen)) if n_gen_mix > 0 else np.array([], dtype=int)

        # Interleave domain and general minibatches
        steps_dom = max(1, math.ceil(len(dom_idx) / batch_size))
        for step in range(steps_dom):
            d_slice = dom_idx[step * batch_size : (step + 1) * batch_size]
            opt_adapt.zero_grad()
            loss = F.cross_entropy(model.forward_domain(x_dom_tr[d_slice]), y_dom_tr[d_slice])

            if len(gen_idx) > 0:
                g_start = (step * batch_size) % len(gen_idx)
                g_slice = gen_idx[g_start : g_start + batch_size]
                if len(g_slice) > 0:
                    loss = loss + F.cross_entropy(
                        model.forward_general(x_gen_tr[g_slice]), y_gen_tr[g_slice]
                    )

            loss.backward()
            opt_adapt.step()

    post_gen_acc = _eval_accuracy(model, x_gen_te, y_gen_te, "general")
    post_dom_acc = _eval_accuracy(model, x_dom_te, y_dom_te, "domain")

    forgetting_delta = base_gen_acc - post_gen_acc
    denom = post_gen_acc + post_dom_acc
    harmonic = (2.0 * post_gen_acc * post_dom_acc / denom) if denom > 0 else 0.0
    # Win-rate proxy: average improvement/retention across both tasks vs base
    dom_gain = max(0.0, min(1.0, 0.5 + (post_dom_acc - base_dom_acc)))
    gen_ret = max(0.0, min(1.0, 0.5 + (post_gen_acc - base_gen_acc)))
    win_rate_proxy = 0.5 * dom_gain + 0.5 * gen_ret

    return BenchmarkResult(
        seed=seed,
        general_ratio=general_ratio,
        schedule=schedule,
        curation_mode=curation_mode,
        lora_r=lora_r,
        base_general_acc=base_gen_acc,
        base_domain_acc=base_dom_acc,
        post_general_acc=post_gen_acc,
        post_domain_acc=post_dom_acc,
        forgetting_delta=forgetting_delta,
        harmonic_score=harmonic,
        win_rate_proxy=win_rate_proxy,
    )
