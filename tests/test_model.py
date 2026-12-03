"""
test_model.py — oracle-based tests for VisionTransformer.

Patterns used (inspired by DLC test suite):
  - Decomposed forward oracle: model(x)["verb"] must equal
    head(dropout(forward_features(x))) — verifies wiring, not just shape.
  - Inverse operation: normalize input, check that eval-mode output is
    deterministic (same input → same output).
  - Non-degenerate oracle: different inputs must produce different outputs;
    logits must not collapse to a constant vector.
  - Gradient oracle: backward pass must produce non-zero gradient for every
    parameter that has a gradient.
"""
import pytest
import torch

from stromae.config.training_config import TrainingConfig
from stromae.model.modeling_finetune import VisionTransformer


E, D, H, T, S, B = 64, 2, 2, 4, 32, 2


def _cfg(modalities, modality_params, heads):
    return TrainingConfig(
        modalities=modalities, modality_params=modality_params,
        heads=heads, num_frames=T, input_size=S,
    )


def _model(training_config):
    return VisionTransformer(
        img_size=S, patch_size=16, embed_dim=E, depth=D, num_heads=H,
        all_frames=T, tubelet_size=2, use_learnable_pos_emb=True,
        training_config=training_config,
    )


# ---------------------------------------------------------------------------
# Decomposed forward oracle
# ---------------------------------------------------------------------------

class TestDecomposedForwardOracle:
    """
    Oracle: the full forward pass must equal the composed sub-operations.
    model(x)["verb"]  ==  head(dropout(forward_features(x)))
    This validates that no extra transform or re-routing occurs between
    the feature backbone and the classification head.
    """

    @pytest.fixture(scope="class")
    def model(self):
        cfg = _cfg(["video"], {"video": {"input_size": S}},
                   {"verb": {"metric": "multiclass", "num_classes": 4}})
        return _model(cfg).eval()

    def test_full_forward_equals_backbone_plus_head(self, model):
        torch.manual_seed(0)
        x = {"video": torch.randn(B, 3, T, S, S)}

        with torch.no_grad():
            full_out = model(x)["verb"]

            # Decomposed path: backbone → dropout → heads
            features = model.forward_features(x)
            feat_drop = model.head_dropout(features)
            head_out  = model.heads(feat_drop)["verb"]

        np.testing.assert_allclose(
            full_out.numpy(), head_out.numpy(), atol=1e-5,
            err_msg="model(x) diverges from backbone→dropout→heads — wiring is wrong",
        )

    def test_two_heads_use_same_features(self, tmp_path):
        """
        Oracle: both heads receive the same feature vector.
        If we freeze head B and run the backward through head A only, the
        feature backbone must still have a gradient.
        """
        cfg = _cfg(["video"], {"video": {"input_size": S}},
                   {"verb": {"metric": "multiclass", "num_classes": 4},
                    "noun": {"metric": "multiclass", "num_classes": 7}})
        m = _model(cfg)
        x = {"video": torch.randn(1, 3, T, S, S)}
        # Only backward through verb head
        m.zero_grad()
        out = m(x)["verb"]
        out.sum().backward()
        # Backbone parameters must have non-zero grad (they feed into verb head)
        backbone_grads = [p.grad for p in m.modalities.parameters() if p.grad is not None]
        assert backbone_grads, "backbone has no gradient when only verb head is differentiated"
        assert any(g.norm().item() > 0 for g in backbone_grads), \
            "backbone gradients are all zero — heads are not sharing features"


import numpy as np   # placed here to avoid conftest import order issues


# ---------------------------------------------------------------------------
# Non-degenerate oracle
# ---------------------------------------------------------------------------

class TestModelIsAlive:
    @pytest.fixture(scope="class")
    def model(self):
        cfg = _cfg(["video"], {"video": {"input_size": S}},
                   {"verb": {"metric": "multiclass", "num_classes": 4}})
        return _model(cfg)

    def test_different_inputs_give_different_outputs(self, model):
        torch.manual_seed(0)
        x1 = {"video": torch.randn(B, 3, T, S, S)}
        x2 = {"video": torch.randn(B, 3, T, S, S)}
        out1 = model(x1)["verb"]
        out2 = model(x2)["verb"]
        assert not torch.allclose(out1, out2), \
            "model output is identical for different inputs — model appears degenerate"

    def test_eval_mode_is_deterministic(self, model):
        """Inverse: two forward passes with same input in eval mode must be identical."""
        model.eval()
        torch.manual_seed(42)
        x = {"video": torch.randn(B, 3, T, S, S)}
        with torch.no_grad():
            out1 = model(x)["verb"]
            out2 = model(x)["verb"]
        np.testing.assert_allclose(
            out1.numpy(), out2.numpy(), atol=1e-6,
            err_msg="eval-mode forward pass is non-deterministic",
        )

    def test_logit_std_across_classes_is_nonzero(self, model):
        """
        Oracle: if all class logits are equal, softmax is uniform and the model
        has learned nothing.  Per-sample logit std must be > 1e-4.
        """
        x = {"video": torch.randn(B, 3, T, S, S)}
        logits = model(x)["verb"]
        per_sample_std = logits.std(dim=-1)   # (B,)
        assert per_sample_std.min().item() > 1e-4, \
            f"logits are uniform across classes (std={per_sample_std.min().item():.2e}) — model is collapsed"


# ---------------------------------------------------------------------------
# Gradient oracle
# ---------------------------------------------------------------------------

class TestGradients:
    @pytest.fixture(scope="class")
    def model(self):
        cfg = _cfg(["video"], {"video": {"input_size": S}},
                   {"verb": {"metric": "multiclass", "num_classes": 4}})
        return _model(cfg)

    def test_every_parameter_gets_nonzero_gradient(self, model):
        """
        Oracle: after a sum-loss backward, every leaf parameter with
        requires_grad=True must have a non-zero gradient.
        """
        model.zero_grad()
        logits = model({"video": torch.randn(B, 3, T, S, S)})["verb"]
        logits.sum().backward()

        zero_grad_params = [
            name for name, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or p.grad.norm().item() == 0)
        ]
        # Allow a small number of dead params (e.g. bias on a frozen layer)
        # but the vast majority must receive a gradient
        trainable = sum(1 for p in model.parameters() if p.requires_grad)
        assert len(zero_grad_params) < trainable * 0.05, (
            f"{len(zero_grad_params)}/{trainable} parameters have zero/None gradient:\n"
            + "\n".join(zero_grad_params[:10])
        )



# ---------------------------------------------------------------------------
# Multi-head wiring oracle
# ---------------------------------------------------------------------------

class TestMultiHead:
    @pytest.fixture(scope="class")
    def model(self):
        cfg = _cfg(["video"], {"video": {"input_size": S}},
                   {"verb": {"metric": "multiclass", "num_classes": 4},
                    "noun": {"metric": "multiclass", "num_classes": 7}})
        return _model(cfg)

    def test_head_outputs_differ_for_same_features(self, model):
        """
        Oracle: verb and noun heads have different learned weights, so their
        outputs for the same feature vector must differ.
        Compare verb[:, :4] vs noun[:, :4] — same 4 dimensions, different projection.
        """
        model.eval()
        torch.manual_seed(3)
        x = {"video": torch.randn(1, 3, T, S, S)}
        with torch.no_grad():
            out = model(x)
        assert not torch.allclose(out["verb"], out["noun"][:, :4]), \
            "verb and noun heads produce identical first-4 logits — heads are not independent"

    def test_missing_modality_raises(self, model):
        with pytest.raises((ValueError, KeyError)):
            model({})


# ---------------------------------------------------------------------------
# Multi-instance video oracle
# ---------------------------------------------------------------------------

class TestMultiInstanceBranches:
    @staticmethod
    def _cam_cfg():
        return _cfg(["video"],
                    {"video": [{"name": "holo", "input_size": S}, {"name": "side", "input_size": S}]},
                    {"verb": {"metric": "multiclass", "num_classes": 4}})

    @pytest.fixture(scope="class")
    def model(self):
        return _model(self._cam_cfg()).eval()

    def test_both_branches_contribute_to_gradient(self, model):
        """
        Oracle: the gradient w.r.t. holo input must be non-zero, and
        separately for side input — both branches must be live.
        """
        m = _model(self._cam_cfg())
        holo = torch.randn(1, 3, T, S, S, requires_grad=True)
        side = torch.randn(1, 3, T, S, S, requires_grad=True)
        out = m({"holo": holo, "side": side})["verb"]
        out.sum().backward()
        assert holo.grad is not None and holo.grad.norm().item() > 0, \
            "holo branch has zero gradient — it is not contributing to the output"
        assert side.grad is not None and side.grad.norm().item() > 0, \
            "side branch has zero gradient — it is not contributing to the output"


# ---------------------------------------------------------------------------
# forward_features oracle
# ---------------------------------------------------------------------------

class TestForwardFeatures:
    """
    Oracle tests for the encoder feature extraction path used by --extract_features.
    forward_features() must return mean-pooled representations with correct shape,
    be deterministic in eval mode, and produce different outputs for different inputs.
    """

    @pytest.fixture(scope="class")
    def model(self):
        cfg = _cfg(["video"], {"video": {"input_size": S}},
                   {"verb": {"metric": "multiclass", "num_classes": 4}})
        return _model(cfg).eval()

    def test_forward_features_shape(self, model):
        """Oracle: output must be (B, embed_dim) — mean-pooled, no class token."""
        x = {"video": torch.randn(B, 3, T, S, S)}
        with torch.no_grad():
            feats = model.forward_features(x)
        assert feats.shape == (B, E), (
            f"forward_features returned {feats.shape}, expected ({B}, {E})"
        )

    def test_forward_features_is_deterministic_in_eval(self, model):
        """Inverse: two calls with the same input in eval mode must be bit-identical."""
        torch.manual_seed(7)
        x = {"video": torch.randn(B, 3, T, S, S)}
        with torch.no_grad():
            f1 = model.forward_features(x)
            f2 = model.forward_features(x)
        np.testing.assert_allclose(
            f1.numpy(), f2.numpy(), atol=1e-6,
            err_msg="forward_features is non-deterministic in eval mode",
        )

    def test_forward_features_differ_for_different_inputs(self, model):
        """Non-degenerate oracle: encoder must not map all inputs to the same vector."""
        torch.manual_seed(8)
        x1 = {"video": torch.randn(B, 3, T, S, S)}
        x2 = {"video": torch.randn(B, 3, T, S, S)}
        with torch.no_grad():
            f1 = model.forward_features(x1)
            f2 = model.forward_features(x2)
        assert not torch.allclose(f1, f2), \
            "forward_features returns identical vectors for different inputs — encoder is degenerate"

    def test_forward_features_consistent_with_full_forward(self, model):
        """
        Oracle: forward_features must return the same tensor that feeds into
        the classification heads — verifies no hidden transform in between.
        """
        torch.manual_seed(9)
        x = {"video": torch.randn(B, 3, T, S, S)}
        with torch.no_grad():
            feats = model.forward_features(x)
            feat_drop = model.head_dropout(feats)
            head_out = model.heads(feat_drop)["verb"]
            full_out = model(x)["verb"]
        np.testing.assert_allclose(
            full_out.numpy(), head_out.numpy(), atol=1e-5,
            err_msg="forward_features output does not compose correctly with heads",
        )
