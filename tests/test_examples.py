"""
test_examples.py — the configs and example helpers shipped inside the package.
"""
import pytest
from stromae.config import RunConfig, example_config
from stromae.examples import copy_examples

yaml = pytest.importorskip("yaml", reason="PyYAML not installed")

PACKAGED = ["esk_holo_body", "mammalps_vas"]


@pytest.mark.parametrize("name", PACKAGED)
def test_packaged_config_loads_validates_and_resolves_heads(name):
    training = RunConfig.from_file(example_config(name)).training
    training.validate()
    resolved = training.resolve_head_settings()
    assert resolved.head_idx == list(range(len(training.heads)))


def test_unknown_example_config_lists_available():
    with pytest.raises(FileNotFoundError, match="mammalps_vas"):
        example_config("does_not_exist")


def test_copy_examples_writes_scripts_and_configs_and_keeps_edits(tmp_path):
    copy_examples(tmp_path)
    assert (tmp_path / "examples" / "mammalps_training.py").is_file()
    assert not (tmp_path / "examples" / "__init__.py").exists()
    assert sorted(p.stem for p in (tmp_path / "configs").glob("*.yaml")) == PACKAGED

    edited = tmp_path / "configs" / "mammalps_vas.yaml"
    edited.write_text("edited")
    copy_examples(tmp_path)
    assert edited.read_text() == "edited"

