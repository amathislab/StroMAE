"""
Dataset configuration: the fixed, physical shape of a dataset on disk.

A ``DatasetConfig`` describes where a dataset's files live and how to parse
its annotation CSV — nothing about which modalities or heads a given
training run actually uses (that's :class:`~stromae.config.TrainingConfig`,
see :class:`~stromae.config.RunConfig` for how the two combine). Every field
has a default, so ``DatasetConfig()`` works standalone — a run YAML's
``dataset:`` section only needs to set whatever differs from a plain,
explicit-paths dataset.
"""
from dataclasses import dataclass, fields
from typing import Optional


@dataclass
class DatasetConfig:
    """The physical shape of one dataset: where its files live and how to
    read its annotation CSV.
    """

    # Where this dataset's files live on disk.
    video_path: Optional[str] = None
    anno_path: Optional[str] = None
    crop_path: Optional[str] = None
    audio_path: Optional[str] = None
    segmap_path: Optional[str] = None
    pose_path: Optional[str] = None
    features_path: Optional[str] = None

    csv_delimiter: str = ','

    # Audio loading mode:
    # "clip"      — audio file is pre-cut to match the video clip (MammAlps style).
    #               File resolved as {audio_path}/{video_path_no_ext}.wav, full file loaded.
    # "timestamp" — audio file is a session-level recording (or any file longer than the clip).
    #               CSV must contain start/end timestamps; the matching segment is sliced out.
    audio_mode: str = "clip"

    # Path resolution mode for non-video modalities (pose, audio, segmap).
    # None (default) — explicit paths required: each modality must have a dedicated
    #   column in the CSV (e.g. 'pose_path', 'audio_path', 'segmap_path').
    # 'dirname'        — infer from video: use dirname(video_path) as the base directory
    #   for all modalities.  Works when all modality files live alongside the video.
    # 'subject_session' — infer from the first two path segments of video_path as a
    #   shared subject/session root.  Use for ESK-style datasets where modalities are
    #   siblings of the video directory rather than co-located with it.
    path_inference: Optional[str] = None

    task_type: str = "action_recognition"  # action_recognition, video_classification, etc.

    def validate(self):
        """Validate structural correctness (paths/scalars only — modality and
        head shape live on TrainingConfig, see its own ``validate()``).
        """
        errors = []
        _VALID_PATH_INFERENCE = (None, 'dirname', 'subject_session')
        if self.path_inference not in _VALID_PATH_INFERENCE:
            errors.append(
                f"'path_inference' must be one of {_VALID_PATH_INFERENCE}, "
                f"got '{self.path_inference}'."
            )
        if self.audio_mode not in ('clip', 'timestamp'):
            errors.append(f"'audio_mode' must be 'clip' or 'timestamp', got '{self.audio_mode}'.")
        if not isinstance(self.csv_delimiter, str) or len(self.csv_delimiter) != 1:
            errors.append(f"'csv_delimiter' must be a single character, got {self.csv_delimiter!r}.")

        if errors:
            bullet_list = "\n".join(f"  • {e}" for e in errors)
            raise ValueError(f"DatasetConfig has {len(errors)} validation error(s):\n{bullet_list}")

    @classmethod
    def from_dict(cls, data: dict) -> "DatasetConfig":
        """Build a DatasetConfig from a field-override mapping (the dict-level
        counterpart used directly by :class:`~stromae.config.RunConfig`).
        """
        valid_fields = {f.name for f in fields(cls)}
        unknown = set(data) - valid_fields
        if unknown:
            raise ValueError(f"Unknown DatasetConfig field(s): {sorted(unknown)}")
        return cls(**data)
