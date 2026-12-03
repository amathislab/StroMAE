"""
test_optim_utils.py — oracle-based tests for optimizer and training utilities.

Patterns used:
  - Formula oracle: compute get_grad_norm_ result with a Pythagorean triple
    (3, 4 → norm 5) so the expected value is exact.
  - Formula oracle: cosine_scheduler boundary values are analytically exact
    (cos(0) = 1 forces schedule[0] == base_value exactly).
  - Invariant oracle: bias / 1-D params must land in the no_decay group;
    weight matrices must land in the decay group.
  - Behavioural oracle: after a scaler step, weights must change and the
    returned gradient norm must be positive.
"""
import math
import numpy as np
import pytest
import torch
import torch.nn as nn

from stromae.model.optim_factory import LayerDecayValueAssigner, get_parameter_groups
from stromae.model.utils import (
    NativeScalerWithGradNormCount,
    SmoothedValue,
    cosine_scheduler,
    get_grad_norm_,
)


# ---------------------------------------------------------------------------
# get_grad_norm_ — formula oracle
# ---------------------------------------------------------------------------

class TestGetGradNormOracle:
    def test_pythagorean_triple_gives_exact_norm(self):
        """Gradient [3, 4] has L2 norm exactly 5 — no rounding ambiguity."""
        p = torch.zeros(2, requires_grad=True)
        p.grad = torch.tensor([3.0, 4.0])
        norm = get_grad_norm_([p])
        np.testing.assert_allclose(norm.item(), 5.0, atol=1e-5,
            err_msg=f"expected norm 5.0, got {norm.item()}")

    def test_two_params_norm_is_combined(self):
        """Params [3, 0] and [0, 4]: combined L2 norm = sqrt(9+16) = 5."""
        p1, p2 = torch.zeros(1), torch.zeros(1)
        p1.grad = torch.tensor([3.0])
        p2.grad = torch.tensor([4.0])
        norm = get_grad_norm_([p1, p2])
        np.testing.assert_allclose(norm.item(), 5.0, atol=1e-5)

    def test_empty_list_returns_zero(self):
        assert get_grad_norm_([]).item() == 0.0

    def test_params_without_grad_are_skipped(self):
        """A parameter with grad=None must not contribute to the norm."""
        p_with = torch.zeros(1)
        p_with.grad = torch.tensor([5.0])
        p_without = torch.zeros(1)   # grad stays None
        norm = get_grad_norm_([p_with, p_without])
        np.testing.assert_allclose(norm.item(), 5.0, atol=1e-5)


# ---------------------------------------------------------------------------
# cosine_scheduler — formula oracle
# ---------------------------------------------------------------------------

class TestCosineSchedulerOracle:
    def test_first_value_equals_base_value(self):
        """cos(0) = 1, so schedule[0] = final + 0.5*(base-final)*2 = base exactly."""
        schedule = cosine_scheduler(base_value=1.0, final_value=0.0,
                                    epochs=10, niter_per_ep=100)
        np.testing.assert_allclose(schedule[0], 1.0, atol=1e-6)

    def test_length_equals_epochs_times_steps(self):
        schedule = cosine_scheduler(base_value=1.0, final_value=0.0,
                                    epochs=5, niter_per_ep=20)
        assert len(schedule) == 100

    def test_schedule_is_monotonically_nonincreasing(self):
        schedule = cosine_scheduler(base_value=1.0, final_value=0.0,
                                    epochs=10, niter_per_ep=50)
        diffs = np.diff(schedule)
        assert (diffs <= 1e-9).all(), \
            f"schedule is not monotone; first increase at index {np.argmax(diffs > 1e-9)}"

    def test_warmup_segment_is_linear(self):
        """With warmup_epochs=2 and niter_per_ep=10, first 20 steps must be linspace(0, base)."""
        schedule = cosine_scheduler(
            base_value=1.0, final_value=0.0,
            epochs=10, niter_per_ep=10,
            warmup_epochs=2, start_warmup_value=0.0,
        )
        expected = np.linspace(0.0, 1.0, 20)
        np.testing.assert_allclose(schedule[:20], expected, atol=1e-6,
            err_msg="warmup segment is not a linear ramp")

    def test_final_value_is_approached(self):
        """For large N, the last scheduled value must be close to final_value."""
        schedule = cosine_scheduler(base_value=1.0, final_value=0.1,
                                    epochs=200, niter_per_ep=100)
        assert abs(schedule[-1] - 0.1) < 0.02, \
            f"last schedule value {schedule[-1]:.4f} too far from final_value 0.1"


# ---------------------------------------------------------------------------
# LayerDecayValueAssigner — index oracle
# ---------------------------------------------------------------------------

class TestLayerDecayValueAssigner:
    def test_get_scale_returns_indexed_value(self):
        assigner = LayerDecayValueAssigner([0.5, 0.7, 0.9, 1.0])
        assert assigner.get_scale(0) == pytest.approx(0.5)
        assert assigner.get_scale(2) == pytest.approx(0.9)
        assert assigner.get_scale(3) == pytest.approx(1.0)

    def test_negative_layer_id_returns_first_value(self):
        """Layers before the first index (e.g. embeddings) use values[0]."""
        assigner = LayerDecayValueAssigner([0.3, 0.6, 1.0])
        assert assigner.get_scale(-1) == pytest.approx(0.3)

    @pytest.mark.parametrize("name, expected", [
        # multimodal model parameter names (modeling_finetune.VisionTransformer)
        ("modalities.video.patch_embed.proj.weight", -1),
        ("modalities.audio.audio_embed.proj.bias", -1),
        ("modalities.segmap.segmap_embed.proj.weight", -1),
        ("pos_embeds.video", 0),
        ("pos_embeds.audio", 0),
        ("cls_token", 0),
        ("blocks.0.attn.qkv.weight", 1),
        ("blocks.11.mlp.fc2.bias", 12),
        ("fc_norm.weight", 13),
        ("heads.actions.head.0.weight", 13),
        # single-modality names kept from VideoMAE
        ("patch_embed.proj.weight", -1),
        ("pos_embed", 0),
    ])
    def test_layer_ids_put_embeddings_at_the_bottom(self, name, expected):
        """With layer decay, input embeddings must get the smallest lr scale and the
        heads the largest — the multimodal names used to fall through to the top."""
        assigner = LayerDecayValueAssigner([0.8 ** (13 - i) for i in range(14)])
        assert assigner.get_layer_id(name) == expected


# ---------------------------------------------------------------------------
# get_parameter_groups — decay / no_decay oracle
# ---------------------------------------------------------------------------

class TestParameterGroups:
    def test_bias_lands_in_no_decay_group(self):
        """1-D bias tensors must have weight_decay == 0."""
        model = nn.Linear(8, 4)   # has weight (2-D) and bias (1-D)
        groups = get_parameter_groups(model, weight_decay=0.01)
        bias_groups = [g for g in groups
                       if any(p.dim() == 1 for p in g["params"])]
        assert bias_groups, "no group contains the bias"
        for g in bias_groups:
            assert g["weight_decay"] == 0.0, \
                f"bias group has weight_decay={g['weight_decay']}, expected 0"

    def test_weight_matrix_lands_in_decay_group(self):
        """2-D weight tensors must carry the specified weight_decay."""
        model = nn.Linear(8, 4)
        groups = get_parameter_groups(model, weight_decay=0.05)
        weight_groups = [g for g in groups
                         if any(p.dim() > 1 for p in g["params"])]
        assert weight_groups, "no group contains the weight matrix"
        for g in weight_groups:
            assert g["weight_decay"] == pytest.approx(0.05)

    def test_all_trainable_params_are_covered(self):
        """Every parameter with requires_grad must appear in exactly one group."""
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
        groups = get_parameter_groups(model, weight_decay=0.01)
        grouped = [p for g in groups for p in g["params"]]
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert len(grouped) == len(trainable), \
            f"grouped {len(grouped)} params but model has {len(trainable)} trainable"


# ---------------------------------------------------------------------------
# NativeScalerWithGradNormCount — behavioural oracle
# ---------------------------------------------------------------------------

class TestNativeScaler:
    def test_step_changes_model_weights(self):
        """After one scaler step, at least one parameter must have changed."""
        model = nn.Linear(4, 2)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = NativeScalerWithGradNormCount()

        params_before = [p.clone().detach() for p in model.parameters()]
        loss = model(torch.randn(3, 4)).sum()
        scaler(loss, opt, parameters=list(model.parameters()))

        changed = sum(not torch.equal(p, pb)
                      for p, pb in zip(model.parameters(), params_before))
        assert changed > 0, "scaler step did not change any model parameter"

    def test_returned_norm_is_positive(self):
        """The gradient norm returned by the scaler must be > 0."""
        model = nn.Linear(4, 2)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = NativeScalerWithGradNormCount()

        loss = model(torch.randn(3, 4)).sum()
        norm = scaler(loss, opt, parameters=list(model.parameters()))

        assert norm is not None, "scaler returned None norm"
        assert norm.item() > 0, f"gradient norm is {norm.item()}, expected > 0"

    def test_state_dict_roundtrip(self):
        """save → load must restore identical scaler state."""
        scaler = NativeScalerWithGradNormCount()
        sd = scaler.state_dict()
        scaler2 = NativeScalerWithGradNormCount()
        scaler2.load_state_dict(sd)
        assert scaler2.state_dict() == sd


# ---------------------------------------------------------------------------
# SmoothedValue — formula oracle
# ---------------------------------------------------------------------------

class TestSmoothedValue:
    def test_global_avg_matches_formula(self):
        """global_avg = total / count — checked against manual sum."""
        sv = SmoothedValue(window_size=100)
        values = [1.0, 2.0, 3.0, 4.0]
        for v in values:
            sv.update(v)
        expected = sum(values) / len(values)
        np.testing.assert_allclose(sv.global_avg, expected, atol=1e-6)

    def test_window_median_ignores_old_values(self):
        """With window_size=3, the oldest value must not affect the median."""
        sv = SmoothedValue(window_size=3)
        for v in [100.0, 1.0, 2.0, 3.0]:  # 100 falls out of the window
            sv.update(v)
        # Window contains [1, 2, 3]; median = 2
        assert sv.median == pytest.approx(2.0)

    def test_value_returns_last_update(self):
        sv = SmoothedValue(window_size=10)
        sv.update(42.0)
        sv.update(7.0)
        assert sv.value == pytest.approx(7.0)
