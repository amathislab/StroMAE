"""
test_training_config.py — unit tests for TrainingConfig.

TrainingConfig carries every training hyperparameter plus the experiment
shape (modalities, modality_params, heads, head_weights) that used to live
on DatasetConfig. Focus: default correctness, override/merge precedence, the
modality/head helper methods, and validate() error messages.
"""
import pytest
from stromae.config.training_config import TrainingConfig


# ---------------------------------------------------------------------------
# Defaults — bare construction and partial overrides
# ---------------------------------------------------------------------------

class TestDefaults:
    def test_bare_construction_uses_all_defaults(self):
        cfg = TrainingConfig()
        assert cfg.epochs == 30
        assert cfg.lr == 1e-3
        assert cfg.head_idx == []  # derived from heads by resolve_head_settings()
        assert cfg.head_losses == []
        assert cfg.head_loss_weights == []
        assert cfg.no_class_weights is False
        assert cfg.use_wandb is False
        assert cfg.modalities == []
        assert cfg.heads == {}
        assert cfg.num_frames == 16
        assert cfg.input_size == 224

    def test_partial_kwarg_override(self):
        cfg = TrainingConfig(lr=1e-4, epochs=50)
        assert cfg.lr == 1e-4
        assert cfg.epochs == 50
        # Everything else stays default
        assert cfg.batch_size == 64
        assert cfg.weight_decay == 0.05

    def test_mutable_list_and_dict_defaults_are_independent_instances(self):
        a = TrainingConfig()
        b = TrainingConfig()
        a.head_idx.append(3)
        a.modalities.append("video")
        assert b.head_idx == []
        assert b.modalities == []


# ---------------------------------------------------------------------------
# from_file — YAML round-trip and override precedence
# ---------------------------------------------------------------------------

class TestFromFile:
    yaml = pytest.importorskip("yaml", reason="PyYAML not installed")

    def test_values_from_yaml_override_defaults(self, tmp_path):
        (tmp_path / "cfg.yaml").write_text("lr: 0.0002\nepochs: 77\n")
        cfg = TrainingConfig.from_file(str(tmp_path / "cfg.yaml"))
        assert cfg.lr == 0.0002
        assert cfg.epochs == 77
        assert cfg.batch_size == 64  # untouched field keeps its default

    def test_from_file_on_top_of_explicit_base(self, tmp_path):
        (tmp_path / "cfg.yaml").write_text("lr: 0.0002\n")
        base = TrainingConfig(epochs=99)
        cfg = TrainingConfig.from_file(str(tmp_path / "cfg.yaml"), base=base)
        assert cfg.epochs == 99
        assert cfg.lr == 0.0002

    def test_unknown_field_in_file_raises(self, tmp_path):
        (tmp_path / "bad.yaml").write_text("not_a_real_field: 1\n")
        with pytest.raises(ValueError, match="not_a_real_field"):
            TrainingConfig.from_file(str(tmp_path / "bad.yaml"))

    def test_bare_scientific_notation_coerced_to_float(self, tmp_path):
        # Regression: PyYAML only resolves scientific notation as a float
        # when it has a decimal point (1.0e-5) — bare notation (1e-5) parses
        # as a str, which used to propagate silently until it crashed deep
        # inside a sampler doing arithmetic on it (int + str TypeError).
        (tmp_path / "cfg.yaml").write_text(
            "lr: 8e-4\nmin_lr: 8e-6\nbalancing_sampling_smoothing: 1e-5\n"
        )
        cfg = TrainingConfig.from_file(str(tmp_path / "cfg.yaml"))
        assert cfg.lr == 8e-4 and isinstance(cfg.lr, float)
        assert cfg.min_lr == 8e-6 and isinstance(cfg.min_lr, float)
        assert cfg.balancing_sampling_smoothing == 1e-5
        assert isinstance(cfg.balancing_sampling_smoothing, float)

    def test_non_numeric_string_for_float_field_raises_clearly(self, tmp_path):
        (tmp_path / "bad.yaml").write_text("lr: not_a_number\n")
        with pytest.raises(ValueError, match="lr.*float"):
            TrainingConfig.from_file(str(tmp_path / "bad.yaml"))

    def test_modalities_and_heads_load_from_yaml(self, tmp_path):
        (tmp_path / "cfg.yaml").write_text("""
modalities: [video, audio]
modality_params:
  video: {input_size: 64}
  audio: {n_mels: 128, audio_length: 512}
heads:
  action:
    metric: multilabel
    num_classes: 11
head_weights:
  action: 3.0
num_frames: 8
""")
        cfg = TrainingConfig.from_file(str(tmp_path / "cfg.yaml"))
        assert cfg.num_frames == 8
        assert cfg.heads["action"]["num_classes"] == 11
        assert cfg.heads["action"]["metric"] == "multilabel"
        assert cfg.head_weights["action"] == 3.0
        assert cfg.modality_params["video"]["input_size"] == 64


# ---------------------------------------------------------------------------
# get_modality_instances — value correctness
# ---------------------------------------------------------------------------

class TestGetModalityInstances:
    def test_single_instance_name_equals_type(self):
        cfg = TrainingConfig(modalities=["video"],
                              heads={"verb": {"metric": "multiclass", "num_classes": 5}})
        assert cfg.get_modality_instances() == [("video", "video")]

    def test_multi_instance_each_entry_has_correct_arch_type(self):
        cfg = TrainingConfig(
            modalities=["video"],
            modality_params={"video": [{"name": "holo"}, {"name": "side"}]},
            heads={"verb": {"metric": "multiclass", "num_classes": 5}},
        )
        # Both camera instances must map to the "video" arch type, not to each other's names
        instances = cfg.get_modality_instances()
        assert all(arch == "video" for _, arch in instances)
        assert [name for name, _ in instances] == ["holo", "side"]

    def test_mixed_modalities_types_are_not_swapped(self):
        # Regression: ensure pose doesn't get tagged as video and vice versa
        cfg = TrainingConfig(
            modalities=["video", "pose"],
            modality_params={"video": {"input_size": 224}, "pose": {}},
            heads={"verb": {"metric": "multiclass", "num_classes": 5}},
        )
        type_map = dict(cfg.get_modality_instances())
        assert type_map["video"] == "video"
        assert type_map["pose"] == "pose"


class TestGetInstanceParams:
    def test_path_replace_survives_roundtrip(self):
        cfg = TrainingConfig(
            modalities=["video"],
            modality_params={"video": [
                {"name": "side", "path_replace": ["hololens", "output0"]},
            ]},
            heads={"verb": {"metric": "multiclass", "num_classes": 5}},
        )
        pr = cfg.get_instance_params("side", "video")["path_replace"]
        assert pr == ["hololens", "output0"]


class TestGetModalityType:
    def test_named_camera_resolves_to_video_not_own_name(self):
        cfg = TrainingConfig(
            modalities=["video"],
            modality_params={"video": [{"name": "holo"}, {"name": "side"}]},
            heads={"verb": {"metric": "multiclass", "num_classes": 5}},
        )
        # The arch type must be "video", never "holo" or "side"
        assert cfg.get_modality_type("holo") == "video"
        assert cfg.get_modality_type("side") == "video"

    def test_unknown_instance_raises_with_name_in_message(self):
        cfg = TrainingConfig(modalities=["video"],
                              heads={"verb": {"metric": "multiclass", "num_classes": 5}})
        with pytest.raises(ValueError, match="ghost"):
            cfg.get_modality_type("ghost")


class TestHeadHelpers:
    def test_get_csv_column_defaults_to_head_name(self):
        cfg = TrainingConfig(modalities=["video"],
                              heads={"verb": {"metric": "multiclass", "num_classes": 5}})
        assert cfg.get_csv_column("verb") == "verb"

    def test_get_csv_column_honors_override(self):
        cfg = TrainingConfig(modalities=["video"],
                              heads={"verb": {"metric": "multiclass", "num_classes": 5, "csv_column": "Verb_label"}})
        assert cfg.get_csv_column("verb") == "Verb_label"

    def test_get_num_classes_for_head_raises_if_unresolved(self):
        cfg = TrainingConfig(modalities=["video"], heads={"verb": {"metric": "multiclass"}})
        with pytest.raises(ValueError, match="has not been resolved yet"):
            cfg.get_num_classes_for_head("verb")

    def test_get_head_weight_defaults_to_one(self):
        cfg = TrainingConfig(modalities=["video"],
                              heads={"verb": {"metric": "multiclass", "num_classes": 5}})
        assert cfg.get_head_weight("verb") == 1.0
        assert cfg.get_head_weight("ghost") == 1.0


# ---------------------------------------------------------------------------
# validate() — error message content (not just that it raises)
# ---------------------------------------------------------------------------

class TestValidateErrorMessages:
    def test_unknown_modality_names_the_bad_type(self):
        cfg = TrainingConfig(modalities=["dummy"],
                              heads={"verb": {"metric": "multiclass", "num_classes": 5}})
        with pytest.raises(ValueError, match="dummy"):
            cfg.validate()

    def test_bad_metric_names_the_allowed_values(self):
        cfg = TrainingConfig(modalities=["video"],
                              heads={"verb": {"metric": "regression", "num_classes": 5}})
        with pytest.raises(ValueError, match="multiclass.*multilabel|multilabel.*multiclass"):
            cfg.validate()

    def test_stale_params_key_names_the_offending_key(self):
        cfg = TrainingConfig(
            modalities=["video"],
            modality_params={"audio": {}},
            heads={"verb": {"metric": "multiclass", "num_classes": 5}},
        )
        with pytest.raises(ValueError, match="audio"):
            cfg.validate()

    def test_ghost_weight_key_names_the_offending_head(self):
        cfg = TrainingConfig(
            modalities=["video"],
            heads={"verb": {"metric": "multiclass", "num_classes": 5}},
            head_weights={"ghost_head": 1.0},
        )
        with pytest.raises(ValueError, match="ghost_head"):
            cfg.validate()

    def test_all_errors_collected_before_raising(self):
        # Empty modalities AND empty heads = 2 errors; must see both
        cfg = TrainingConfig(modalities=[], heads={})
        with pytest.raises(ValueError) as exc:
            cfg.validate()
        assert "2 validation error" in str(exc.value)

    def test_invalid_pose_component_names_the_bad_value(self):
        cfg = TrainingConfig(
            modalities=["pose"],
            modality_params={"pose": {"pose_components": ["body", "finger"]}},
            heads={"verb": {"metric": "multiclass", "num_classes": 5}},
        )
        with pytest.raises(ValueError, match="finger"):
            cfg.validate()


# ---------------------------------------------------------------------------
# resolve_head_settings() — head_idx / head_losses / head_loss_weights from heads
# ---------------------------------------------------------------------------

class TestResolveHeadSettings:
    HEADS = {
        "actions": {"metric": "multilabel"},
        "activity": {"metric": "multiclass"},
    }

    def test_empty_settings_are_derived_from_heads(self):
        cfg = TrainingConfig(heads=self.HEADS, head_weights={"actions": 3.0})
        r = cfg.resolve_head_settings()
        assert r.head_idx == [0, 1]
        assert r.head_losses == ["binary_cross_entropy", "cross_entropy"]
        assert r.head_loss_weights == [3.0, 1.0]

    def test_explicit_settings_are_kept(self):
        cfg = TrainingConfig(heads=self.HEADS, head_idx=[1], head_losses=["cross_entropy"],
                             head_loss_weights=[2.0])
        r = cfg.resolve_head_settings()
        assert (r.head_idx, r.head_losses, r.head_loss_weights) == ([1], ["cross_entropy"], [2.0])

    def test_does_not_mutate_original(self):
        cfg = TrainingConfig(heads=self.HEADS)
        cfg.resolve_head_settings()
        assert cfg.head_idx == []

    def test_out_of_range_head_idx_names_heads(self):
        cfg = TrainingConfig(heads=self.HEADS, head_idx=[0, 1, 2])
        with pytest.raises(ValueError, match="out of range"):
            cfg.resolve_head_settings()

    def test_length_mismatch_raises(self):
        cfg = TrainingConfig(heads=self.HEADS, head_losses=["cross_entropy"])
        with pytest.raises(ValueError, match="one entry per trained head"):
            cfg.resolve_head_settings()

    def test_bce_on_multiclass_head_raises(self):
        cfg = TrainingConfig(heads=self.HEADS,
                             head_losses=["binary_cross_entropy", "binary_cross_entropy"])
        with pytest.raises(ValueError, match="'activity' is multiclass"):
            cfg.resolve_head_settings()

    def test_ce_on_multilabel_with_class_weights_warns(self, capsys):
        cfg = TrainingConfig(heads=self.HEADS, head_losses=["cross_entropy", "cross_entropy"])
        cfg.resolve_head_settings()
        assert "'actions' is multilabel but uses cross_entropy" in capsys.readouterr().out

    def test_ce_on_multilabel_without_class_weights_is_quiet(self, capsys):
        cfg = TrainingConfig(heads=self.HEADS, head_losses=["cross_entropy", "cross_entropy"],
                             no_class_weights=True)
        cfg.resolve_head_settings()
        assert capsys.readouterr().out == ""
