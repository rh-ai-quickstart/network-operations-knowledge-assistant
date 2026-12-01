"""OSFT mechanics (torch required — skipped when torch is not installed).

Install the heavy runtime to run these: uv sync --group train
"""

import pytest

torch = pytest.importorskip("torch")
from noka_osft.osft import (  # noqa: E402
    OsftLinear,
    adapter_rank,
    attach_adapters,
    merge_adapters,
    orthogonal_rows,
    trainable_parameter_count,
)
from torch import nn  # noqa: E402


def tiny_model():
    """A llama-like stack using the target projection names."""
    return nn.Sequential(
        nn.Linear(16, 16),
        nn.Sequential(nn.Linear(16, 8), nn.Linear(8, 16)),
        nn.Linear(16, 4),
    )


def test_orthogonal_rows_are_orthonormal():
    rows = orthogonal_rows(16, 5, torch.Generator().manual_seed(0))
    assert rows.shape == (5, 16)
    identity = rows @ rows.transpose(0, 1)
    assert torch.allclose(identity, torch.eye(5), atol=1e-5)


def test_orthogonal_rows_deterministic_per_seed():
    generator_a = torch.Generator().manual_seed(7)
    generator_b = torch.Generator().manual_seed(7)
    assert torch.equal(orthogonal_rows(8, 3, generator_a), orthogonal_rows(8, 3, generator_b))


def test_orthogonal_rows_clamps_rank_to_width():
    assert orthogonal_rows(4, 10, torch.Generator().manual_seed(0)).shape == (4, 4)


def test_adapter_rank_rounds_ratio():
    assert adapter_rank(64, 128, 0.25) == 16
    assert adapter_rank(64, 128, 0.5) == 32
    assert adapter_rank(3, 128, 0.25) == 1  # never below one


def test_zero_initialized_update_is_a_noop():
    base = nn.Linear(16, 8)
    adapter = OsftLinear(base, 4, torch.Generator().manual_seed(0))
    inputs = torch.randn(3, 16)
    assert torch.allclose(adapter(inputs), base(inputs))


def test_adapter_matches_base_weight_dtype():
    # Production path: gpt-oss-20b ships pre-quantized MXFP4. With
    # accelerate (in the ``train`` group) and no kernels, transformers
    # dequantizes it to bf16 at load — so the adapters must be created
    # in the base weight's dtype: fp32 A/B against a bf16 base crashes
    # the first training step with "expected m1 and m2 to have the same
    # dtype". The QR itself stays fp32; only A/B are cast.
    base = nn.Linear(16, 8, dtype=torch.bfloat16)
    adapter = OsftLinear(base, 4, torch.Generator().manual_seed(0))
    assert adapter.a.dtype == torch.bfloat16
    assert adapter.b.dtype == torch.bfloat16
    inputs = torch.randn(3, 16, dtype=torch.bfloat16)
    assert adapter(inputs).dtype == torch.bfloat16  # must not raise
    assert adapter.delta_weight().dtype == torch.bfloat16


def test_bf16_adapter_trains_and_merges():
    base = nn.Linear(16, 8, dtype=torch.bfloat16)
    adapter = OsftLinear(base, 4, torch.Generator().manual_seed(0))
    optimizer = torch.optim.AdamW((p for p in adapter.parameters() if p.requires_grad), lr=1e-2)
    inputs = torch.randn(4, 16, dtype=torch.bfloat16)
    target = torch.randn(4, 8, dtype=torch.bfloat16)
    for _ in range(3):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(adapter(inputs), target)
        loss.backward()
        optimizer.step()
    merged = adapter.merge()
    assert merged.weight.dtype == torch.bfloat16


def test_attach_adapters_freezes_everything_but_b():
    model = attach_adapters(named_projection_model(), 0.25, seed=0)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert trainable and all(name.endswith(".b") for name in trainable)


def test_attach_adapters_requires_target_names():
    # No module in tiny_model ends with a target suffix (Sequential child
    # names are "0", "1", "2"): attaching must refuse rather than train
    # nothing — a silent no-op run would look like a successful train.
    with pytest.raises(ValueError, match="nothing to fine-tune"):
        attach_adapters(tiny_model(), 0.25, seed=0)


def named_projection_model():
    return nn.ModuleDict(
        {
            "q_proj": nn.Linear(16, 16),
            "k_proj": nn.Linear(16, 16),
            "gate_proj": nn.Linear(16, 32),
            "lm_head": nn.Linear(16, 100),
        }
    )


def test_attach_adapters_adapts_projections_not_lm_head():
    model = attach_adapters(named_projection_model(), 0.25, seed=0)
    assert isinstance(model.q_proj, OsftLinear)
    assert isinstance(model.gate_proj, OsftLinear)
    assert not isinstance(model.lm_head, OsftLinear)


def test_attach_adapters_warns_when_mlp_suffixes_match_nothing(caplog):
    # The gpt-oss path: MoE experts are fused 3D parameters, not
    # nn.Linear, so only the attention projections match. The reduced
    # trainable surface must be logged loudly with per-suffix counts —
    # never silent.
    attention_only = nn.ModuleDict({"q_proj": nn.Linear(16, 16), "k_proj": nn.Linear(16, 16)})
    with caplog.at_level("WARNING", logger="noka_osft.osft"):
        attach_adapters(attention_only, 0.25, seed=0)
    assert "MLP" in caplog.text
    assert "'q_proj': 1" in caplog.text  # per-suffix match counts


def test_attach_adapters_does_not_warn_for_dense_architectures(caplog):
    # Dense llama/mistral-style models match MLP projections too — no
    # warning.
    with caplog.at_level("WARNING", logger="noka_osft.osft"):
        attach_adapters(named_projection_model(), 0.25, seed=0)
    assert "MLP" not in caplog.text


def test_merge_restores_plain_linears_with_folded_update():
    model = attach_adapters(named_projection_model(), 0.25, seed=0)
    original_weight = model.q_proj.base.weight.clone()
    with torch.no_grad():
        model.q_proj.b.normal_(generator=torch.Generator().manual_seed(1))
    expected_delta = model.q_proj.delta_weight()

    inputs = torch.randn(4, 16)
    with torch.no_grad():
        adapted_output = model.q_proj(inputs)

    merge_adapters(model)
    assert isinstance(model.q_proj, nn.Linear)
    assert torch.allclose(model.q_proj.weight - original_weight, expected_delta, atol=1e-5)
    with torch.no_grad():
        merged_output = model.q_proj(inputs)
    assert torch.allclose(adapted_output, merged_output, atol=1e-5)


def test_training_moves_only_b():
    model = attach_adapters(named_projection_model(), 0.5, seed=0)
    frozen_before = model.q_proj.base.weight.clone()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-2)
    inputs = torch.randn(4, 16)
    target = torch.randn(4, 16)
    for _ in range(5):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model.q_proj(inputs), target)
        loss.backward()
        optimizer.step()
    assert not torch.equal(model.q_proj.b, torch.zeros_like(model.q_proj.b))
    assert torch.equal(model.q_proj.base.weight, frozen_before)


def test_trainable_parameter_count_counts_b_only():
    model = attach_adapters(named_projection_model(), 0.5, seed=0)
    # q_proj/k_proj: b is (8, 16) = 128 each; gate_proj: (8, 32) = 256.
    assert trainable_parameter_count(model) == 128 + 128 + 256
