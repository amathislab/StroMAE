"""
Load a full training run (dataset + training config) from a single YAML/JSON
file. This is the one canonical config shape in stromae: a file with a
``dataset:`` section (mapping onto :class:`DatasetConfig`) and a
``training:`` section (mapping onto :class:`TrainingConfig`)::

    dataset:
      video_path: /data/mammalps/videos
      anno_path: /data/mammalps/anno

    training:
      modalities: [video, audio]
      modality_params:
        video: {input_size: 224}
        audio: {input_size: 224, n_mels: 128, audio_length: 512}
      heads:
        action: {metric: multilabel}
        species: {metric: multiclass}
      head_weights: {action: 3.0, species: 2.0}
      output_dir: /scratch/runs/my_experiment
      lr: 0.0001
      epochs: 50

Both sections are optional — every field on both dataclasses has a default.
At minimum a real run needs ``video_path``/``anno_path`` under ``dataset:``
(every other field there is only needed if it differs from the default).
Everything under ``training:`` is a :class:`TrainingConfig` field.

This one file format is used by both the CLI (``--config_path``) and
``stromae.init()``.
"""
from dataclasses import dataclass
from typing import Dict

from .dataset_configs import DatasetConfig
from .training_config import TrainingConfig


def _load_yaml_or_json(path: str) -> dict:
    from pathlib import Path as _Path
    import json as _json

    p = _Path(path)
    suffix = p.suffix.lower()
    if suffix in ('.yaml', '.yml'):
        try:
            import yaml
        except ImportError:
            raise ImportError(
                "PyYAML is required for .yaml config files. Install it with: pip install pyyaml"
            )
        with open(p) as f:
            return yaml.safe_load(f) or {}
    elif suffix == '.json':
        with open(p) as f:
            return _json.load(f)
    else:
        raise ValueError(f"Unsupported config file extension '{suffix}'. Use .yaml, .yml, or .json.")


@dataclass
class RunConfig:
    dataset: DatasetConfig
    training: TrainingConfig

    @classmethod
    def from_file(cls, path: str) -> "RunConfig":
        data = _load_yaml_or_json(path)

        dataset_data: Dict = data.get('dataset') or {}
        try:
            dataset_cfg = DatasetConfig.from_dict(dataset_data)
        except ValueError as e:
            raise ValueError(f"{e} (in 'dataset:' section of {path})") from e

        training_data = data.get('training', {})
        try:
            training_cfg = TrainingConfig.from_dict(training_data)
        except ValueError as e:
            raise ValueError(f"{e} (in 'training:' section of {path})") from e

        return cls(dataset=dataset_cfg, training=training_cfg)
