"""
test_run.py — unit tests for stromae.init() / Run (update_params, finetune).

Run.finetune() imports `main` lazily from stromae.finetuning *inside the
method*, so tests inject a fake module into sys.modules before calling it —
the real finetuning.py pulls in timm.loss/timm.models.create_model/
timm.utils.ModelEma, none of which conftest.py's mock timm module stubs, so
importing it for real fails in this environment. Injecting into sys.modules
means Python's import machinery never touches the real module.
"""
import sys
import types

import pytest
from stromae.run import Run, init


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def _fake_finetuning(monkeypatch, capture):
    """Install a fake stromae.finetuning module whose main() records the
    training_config it was called with (in `capture`) and returns
    dataclasses.asdict(training_config), mirroring the real main()'s return
    contract without running real training.
    """
    import dataclasses

    def fake_main(dataset_config, training_config):  # same signature as the real main()
        as_dict = dataclasses.asdict(training_config)
        capture.append(as_dict)
        return as_dict

    monkeypatch.setitem(sys.modules, "stromae.finetuning", types.SimpleNamespace(main=fake_main))


yaml = pytest.importorskip("yaml", reason="PyYAML not installed")


# ---------------------------------------------------------------------------
# init() — loads the dataset: + training: sections
# ---------------------------------------------------------------------------

class TestInit:
    def test_dataset_and_training_loaded(self, tmp_path):
        path = _write(tmp_path, "run.yaml", """
dataset:
  video_path: /data/esk/videos
  anno_path: /data/esk/anno

training:
  modalities: [video]
  heads:
    action: {metric: multilabel, num_classes: 4}
  head_weights: {action: 1.0}
  lr: 0.0002
""")
        run = init(path_config=path)
        assert run.config.lr == 0.0002

    def test_overrides_passthrough_reflected_in_config(self, tmp_path):
        path = _write(tmp_path, "run.yaml", """
training:
  modalities: [video]
  heads:
    action: {metric: multilabel, num_classes: 4}
  head_weights: {action: 1.0}
""")
        run = init(path_config=path, lr=5e-4, epochs=9)
        assert run.config.lr == 5e-4
        assert run.config.epochs == 9

    def test_dataset_section_optional(self, tmp_path):
        path = _write(tmp_path, "run.yaml", "training:\n  epochs: 5\n")
        run = init(path_config=path)
        assert run.config.epochs == 5


# ---------------------------------------------------------------------------
# update_params — mutation, validation, chaining
# ---------------------------------------------------------------------------

class TestUpdateParams:
    def test_mutates_in_place_not_reassigned(self, tmp_path):
        path = _write(tmp_path, "run.yaml", "training:\n  lr: 0.001\n")
        run = init(path_config=path)
        before_id = id(run)
        run.update_params(lr=1e-4)
        assert id(run) == before_id
        assert run.config.lr == 1e-4

    def test_returns_self_for_chaining(self, tmp_path):
        path = _write(tmp_path, "run.yaml", "training:\n  lr: 0.001\n")
        run = init(path_config=path)
        assert run.update_params(lr=1e-4) is run

    def test_unknown_field_raises(self, tmp_path):
        path = _write(tmp_path, "run.yaml", "training:\n  lr: 0.001\n")
        run = init(path_config=path)
        with pytest.raises(ValueError, match="not_a_real_field"):
            run.update_params(not_a_real_field=1)

    def test_repeated_calls_compose(self, tmp_path):
        path = _write(tmp_path, "run.yaml", "training:\n  lr: 0.001\n")
        run = init(path_config=path)
        run.update_params(lr=1e-4)
        run.update_params(epochs=2)
        assert run.config.lr == 1e-4
        assert run.config.epochs == 2


# ---------------------------------------------------------------------------
# finetune() — subdirectory derivation, in isolation (no real training)
# ---------------------------------------------------------------------------

class TestFinetune:
    def test_consecutive_calls_use_distinct_numbered_subdirs(self, tmp_path, monkeypatch):
        capture = []
        _fake_finetuning(monkeypatch, capture)
        path = _write(tmp_path, "run.yaml", f"training:\n  output_dir: {tmp_path}\n  lr: 0.001\n")
        run = init(path_config=path)

        run.finetune()
        run.finetune()
        run.finetune()

        assert len(capture) == 3
        dirs = [cfg["output_dir"] for cfg in capture]
        assert dirs == [str(tmp_path / "run_0001"), str(tmp_path / "run_0002"), str(tmp_path / "run_0003")]
        for d in dirs:
            assert __import__("pathlib").Path(d).exists()

    def test_other_fields_untouched_by_wrapper(self, tmp_path, monkeypatch):
        capture = []
        _fake_finetuning(monkeypatch, capture)
        path = _write(tmp_path, "run.yaml", f"training:\n  output_dir: {tmp_path}\n  lr: 0.0005\n  epochs: 11\n")
        run = init(path_config=path)
        run.finetune()
        assert capture[0]["lr"] == 0.0005
        assert capture[0]["epochs"] == 11

    def test_resumes_counter_across_process_from_existing_dirs(self, tmp_path, monkeypatch):
        for i in range(1, 6):
            (tmp_path / f"run_{i:04d}").mkdir()
        capture = []
        _fake_finetuning(monkeypatch, capture)
        path = _write(tmp_path, "run.yaml", f"training:\n  output_dir: {tmp_path}\n")
        run = init(path_config=path)  # constructed AFTER the 5 pre-existing dirs
        run.finetune()
        assert capture[0]["output_dir"] == str(tmp_path / "run_0006")

    def test_missing_output_dir_raises_before_calling_main(self, tmp_path, monkeypatch):
        capture = []
        _fake_finetuning(monkeypatch, capture)
        path = _write(tmp_path, "run.yaml", "training:\n  lr: 0.001\n")  # no output_dir
        run = init(path_config=path)
        with pytest.raises(ValueError, match="output_dir"):
            run.finetune()
        assert capture == []

    def test_return_value_passthrough(self, tmp_path, monkeypatch):
        capture = []
        _fake_finetuning(monkeypatch, capture)
        path = _write(tmp_path, "run.yaml", f"training:\n  output_dir: {tmp_path}\n  lr: 0.0002\n")
        run = init(path_config=path)
        result = run.finetune()
        assert result["lr"] == 0.0002
        assert result["output_dir"] == str(tmp_path / "run_0001")
