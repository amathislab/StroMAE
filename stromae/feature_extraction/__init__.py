"""Per-tracked-individual StroMAE feature extraction.

Wraps the dataset-specific extraction routines (originally the standalone
``d2a_scripts/extract_*_features*.py`` scripts) behind a single
``extract_features(configs, dataset, modality)`` entry point.

Each routine walks a directory of JSON tracking files, crops the tracked
individual out of each video frame, runs it through a StroMAE encoder, and
saves one ``.npy`` file per track (dense, frame-interpolated features).
"""

from . import chimpact_video, mammalps_audio, mammalps_video

_ROUTINES = {
    ("mammalps", "video"): mammalps_video,
    ("mammalps", "audio"): mammalps_audio,
    ("chimpact", "video"): chimpact_video,
}


def extract_features(configs: dict, dataset: str = "mammalps", modality: str = "video"):
    """Run per-tracked-individual StroMAE feature extraction.

    Parameters
    ----------
    configs : dict
        Keyword overrides for the routine's CLI options, e.g. ``data_path``
        (JSON tracking files), ``video_path``, ``output_dir``, ``ckpt_path``,
        ``model``, ``num_frames``. Any option accepted by the routine's
        argparse parser may be set here; unset options keep their default.
    dataset : str, optional
        One of ``"mammalps"``, ``"chimpact"``. Default: ``"mammalps"``.
    modality : str, optional
        One of ``"video"``, ``"audio"`` (audio only supported for
        ``"mammalps"``). Default: ``"video"``.
    """
    key = (dataset, modality)
    routine = _ROUTINES.get(key)
    if routine is None:
        available = ", ".join(f"{d}/{m}" for d, m in sorted(_ROUTINES))
        raise ValueError(
            f"No feature extraction routine for dataset={dataset!r}, "
            f"modality={modality!r}. Available combinations: {available}"
        )

    args = routine.build_parser().parse_args([])
    for key_, value in configs.items():
        if not hasattr(args, key_):
            raise TypeError(
                f"Unknown feature-extraction option {key_!r} for "
                f"dataset={dataset!r}, modality={modality!r}"
            )
        setattr(args, key_, value)

    return routine.main(args)


__all__ = ["extract_features"]
