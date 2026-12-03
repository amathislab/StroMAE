"""
test_config.py — unit tests for DatasetConfig.

DatasetConfig describes only the fixed, physical shape of a dataset on
disk (paths, CSV format) — modality/head shape lives on TrainingConfig
(see test_training_config.py). Every field has a default, so there's no
registry and no required identity: any dataset works, named or not.
"""
import pytest
from stromae.config.dataset_configs import DatasetConfig


class TestValidate:
    def test_bad_path_inference_names_the_bad_value(self):
        cfg = DatasetConfig(path_inference="bogus")
        with pytest.raises(ValueError, match="path_inference"):
            cfg.validate()

    def test_bad_audio_mode_names_the_bad_value(self):
        cfg = DatasetConfig(audio_mode="bogus")
        with pytest.raises(ValueError, match="audio_mode"):
            cfg.validate()

    def test_bad_csv_delimiter_names_the_bad_value(self):
        cfg = DatasetConfig(csv_delimiter="; ")
        with pytest.raises(ValueError, match="csv_delimiter"):
            cfg.validate()

    def test_all_errors_collected_before_raising(self):
        cfg = DatasetConfig(path_inference="bogus", audio_mode="bogus")
        with pytest.raises(ValueError) as exc:
            cfg.validate()
        assert "2 validation error" in str(exc.value)

    def test_bare_construction_passes(self):
        DatasetConfig().validate()


class TestFromDict:
    def test_unknown_field_raises(self):
        with pytest.raises(ValueError, match="not_a_real_field"):
            DatasetConfig.from_dict({"not_a_real_field": 1})

    def test_name_field_is_unknown(self):
        # Regression: 'name' was removed from DatasetConfig once nothing
        # looked datasets up by name any more — a leftover 'name:' key in a
        # config file must fail loudly, not be silently accepted/ignored.
        with pytest.raises(ValueError, match="name"):
            DatasetConfig.from_dict({"name": "mammalps"})

    def test_known_fields_applied(self):
        cfg = DatasetConfig.from_dict({"video_path": "/data/v", "anno_path": "/data/a"})
        assert cfg.video_path == "/data/v"
        assert cfg.anno_path == "/data/a"

    def test_empty_dict_gives_all_defaults(self):
        cfg = DatasetConfig.from_dict({})
        assert cfg == DatasetConfig()
