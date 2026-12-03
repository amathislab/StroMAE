"""
test_run_config.py — unit tests for RunConfig ("one file = one run").

Focus: the file loads both a DatasetConfig and a TrainingConfig, both
sections optional, with correct error messages for a malformed file.
There is no dataset registry and no dataset identity/name — every field
a run needs must be given explicitly (or left at its default).
"""
import pytest
from stromae.config.run_config import RunConfig

yaml = pytest.importorskip("yaml", reason="PyYAML not installed")


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


class TestRunConfigFromFile:
    def test_dataset_and_training_sections_loaded_correctly(self, tmp_path):
        path = _write(tmp_path, "run.yaml", """
dataset:
  video_path: /data/videos
  anno_path: /data/anno

training:
  modalities: [video]
  heads:
    action:
      metric: multilabel
      num_classes: 4
  head_weights: {action: 1.0}
  lr: 0.0002
  epochs: 42
""")
        run_cfg = RunConfig.from_file(path)

        assert run_cfg.dataset.video_path == "/data/videos"
        assert run_cfg.dataset.anno_path == "/data/anno"
        assert run_cfg.training.lr == 0.0002
        assert run_cfg.training.epochs == 42
        assert run_cfg.training.batch_size == 64  # untouched default

    def test_training_section_optional(self, tmp_path):
        path = _write(tmp_path, "run.yaml", """
dataset:
  video_path: /data/videos
""")
        run_cfg = RunConfig.from_file(path)
        assert run_cfg.training.epochs == 30  # pure TrainingConfig default

    def test_dataset_section_optional(self, tmp_path):
        path = _write(tmp_path, "run.yaml", "training:\n  epochs: 5\n")
        run_cfg = RunConfig.from_file(path)
        assert run_cfg.dataset == run_cfg.dataset.__class__()  # all defaults
        assert run_cfg.training.epochs == 5

    def test_both_sections_omitted(self, tmp_path):
        path = _write(tmp_path, "run.yaml", "{}\n")
        run_cfg = RunConfig.from_file(path)
        assert run_cfg.dataset.video_path is None
        assert run_cfg.training.epochs == 30

    def test_no_dataset_identity_required(self, tmp_path):
        # A dataset with "no name associated to it" just works — any set of
        # fields is fine, nothing is looked up or matched against anything.
        path = _write(tmp_path, "run.yaml", """
dataset:
  video_path: /data/some_new_dataset/videos
  anno_path: /data/some_new_dataset/anno
  path_inference: dirname
""")
        run_cfg = RunConfig.from_file(path)
        assert run_cfg.dataset.video_path == "/data/some_new_dataset/videos"
        assert run_cfg.dataset.path_inference == "dirname"

    def test_unknown_training_field_raises(self, tmp_path):
        path = _write(tmp_path, "bad.yaml", "training:\n  not_a_real_field: 1\n")
        with pytest.raises(ValueError, match="not_a_real_field"):
            RunConfig.from_file(path)

    def test_unknown_dataset_field_raises(self, tmp_path):
        path = _write(tmp_path, "bad.yaml", "dataset:\n  not_a_real_dataset_field: 1\n")
        with pytest.raises(ValueError, match="not_a_real_dataset_field"):
            RunConfig.from_file(path)

    def test_stale_name_field_raises(self, tmp_path):
        # Regression: 'name' used to be a required registry key; a config
        # file still carrying it must fail loudly, not be silently accepted.
        path = _write(tmp_path, "bad.yaml", "dataset:\n  name: mammalps\n")
        with pytest.raises(ValueError, match="name"):
            RunConfig.from_file(path)
