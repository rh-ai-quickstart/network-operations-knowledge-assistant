"""Orthogonal subspace fine-tuning (OSFT) mechanics.

OSFT freezes the base model entirely and trains only a low-rank update
whose input directions are a FIXED orthonormal set: for each targeted
linear layer ``W`` (shape out×in), the update is ``ΔW = Bᵀ A`` where
``A`` (rank×in) holds random orthonormal rows (frozen) and ``B`` (rank×out)
is trainable, zero-initialized. Because ``A``'s rows are orthonormal, the
update provably stays in an r-dimensional subspace of the layer's input
space — large enough to absorb the runbook knowledge, small enough to
preserve the base model's general telecom knowledge. ``rank =
max(1, round(unfreeze_rank_ratio · min(in, out)))`` is the knob the
notebooks recommend keeping in 0.2–0.3.

After training, ``merge_adapters`` folds ``ΔW`` back into ``W`` and
restores the plain ``nn.Linear`` modules, so ``save_pretrained`` emits a
vanilla HF checkpoint (no adapter classes, safetensors weights).
"""

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)

# Attention projections: shared across llama-family architectures (llama,
# mistral, gpt-oss). MLP projections exist as nn.Linear only in DENSE
# architectures (llama, mistral) — gpt-oss is MoE, where the experts are
# fused 3D parameters (mlp.experts.gate_up_proj (E, H, 2I) /
# mlp.experts.down_proj (E, I, H)), not nn.Linear, so on gpt-oss only the
# attention projections are adapted (attach_adapters warns when that
# happens). Adapting the fused expert parameters would need a dedicated
# OsftLinear variant and is deliberately out of scope here. lm_head and
# embeddings are deliberately not adapted.
ATTENTION_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_SUFFIXES = ("gate_proj", "up_proj", "down_proj")
TARGET_SUFFIXES = ATTENTION_SUFFIXES + MLP_SUFFIXES


class OsftLinear(nn.Module):
    """A frozen base Linear plus a trainable low-rank orthogonal update."""

    def __init__(self, base: nn.Linear, rank: int, generator: torch.Generator):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if base.bias is not None:
            self.base.bias.requires_grad_(False)
        # A: frozen orthonormal rows (rank × in) — the fixed subspace.
        # A/B must match the base weight's dtype: a bf16 base (e.g.
        # gpt-oss-20b loaded with dtype="auto") against fp32
        # adapters crashes the first training step with a dtype
        # mismatch. The QR itself runs in fp32 (see orthogonal_rows);
        # only the stored matrices are cast.
        dtype = base.weight.dtype
        rows = orthogonal_rows(base.in_features, rank, generator)
        self.a = nn.Parameter(rows.to(dtype), requires_grad=False)
        # B: trainable, zero-initialized (rank × out) — the update starts
        # as a no-op and only the subspace coefficients learn.
        self.b = nn.Parameter(torch.zeros(rank, base.out_features, dtype=dtype))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # y = x·Wᵀ + (x·Aᵀ)·B  ==  base(x) + x·(BᵀA)ᵀ
        return self.base(inputs) + (inputs @ self.a.transpose(0, 1)) @ self.b

    def delta_weight(self) -> torch.Tensor:
        """The learned update ``ΔW = Bᵀ A`` (out × in)."""
        return self.b.transpose(0, 1) @ self.a

    def merge(self) -> nn.Linear:
        """Fold the update into the base weight; return the plain Linear."""
        with torch.no_grad():
            self.base.weight.add_(self.delta_weight())
        return self.base


def orthogonal_rows(in_features: int, rank: int, generator: torch.Generator) -> torch.Tensor:
    """A (rank × in_features) fp32 matrix with orthonormal rows.

    QR of a random Gaussian matrix; the first ``rank`` rows of Qᵀ (the
    first ``rank`` columns of Q) are orthonormal by construction.
    ``rank`` is clamped to the layer width (ratio 1.0 on a narrow layer
    means full-rank, still orthonormal). Always fp32 for QR numerical
    stability — the caller casts to the base weight's dtype.
    """
    rank = min(rank, in_features)
    gaussian = torch.randn(in_features, in_features, dtype=torch.float32, generator=generator)
    q, _ = torch.linalg.qr(gaussian)
    return q.transpose(0, 1)[:rank].contiguous()


def adapter_rank(in_features: int, out_features: int, unfreeze_rank_ratio: float) -> int:
    """rank = round(ratio · min(in, out)), at least 1."""
    return max(1, round(unfreeze_rank_ratio * min(in_features, out_features)))


def attach_adapters(model: nn.Module, unfreeze_rank_ratio: float, seed: int = 0) -> nn.Module:
    """Wrap every targeted Linear in an OsftLinear; freeze everything else.

    Only the ``B`` matrices remain trainable. Raises when the architecture
    exposes none of the target projections (unknown naming, or a tied
    lm_head-only model) — silently training nothing would look like a
    successful run. Warns loudly (with per-suffix match counts) when the
    MLP suffixes match nothing: on MoE models such as gpt-oss the experts
    are fused 3D parameters, not nn.Linear, so only the attention
    projections are adapted — the reduced trainable surface must be
    visible in the logs, not silent.
    """
    generator = torch.Generator().manual_seed(seed)
    model.requires_grad_(False)
    replaced = 0
    matches: dict[str, int] = dict.fromkeys(TARGET_SUFFIXES, 0)
    for _, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear) or not child_name.endswith(TARGET_SUFFIXES):
                continue
            matches[next(suffix for suffix in TARGET_SUFFIXES if child_name.endswith(suffix))] += 1
            rank = adapter_rank(child.in_features, child.out_features, unfreeze_rank_ratio)
            setattr(parent, child_name, OsftLinear(child, rank, generator))
            replaced += 1
    if not replaced:
        raise ValueError(
            f"no Linear modules matching {TARGET_SUFFIXES} in {type(model).__name__} — "
            "nothing to fine-tune"
        )
    if not any(matches[suffix] for suffix in MLP_SUFFIXES):
        logger.warning(
            "no Linear modules matched the MLP suffixes %s — adapting attention "
            "projections only (per-suffix match counts: %s). On MoE models such as "
            "gpt-oss the experts are fused 3D parameters, not nn.Linear; adapting "
            "them is out of scope for this trainer",
            MLP_SUFFIXES,
            matches,
        )
    return model


def merge_adapters(model: nn.Module) -> nn.Module:
    """Fold every OsftLinear update into its base weight, in place."""
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, OsftLinear):
                setattr(parent, child_name, child.merge())
    return model


def trainable_parameter_count(model: nn.Module) -> int:
    """Total number of trainable parameters (the B matrices)."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
