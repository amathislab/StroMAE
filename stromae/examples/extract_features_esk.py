"""EPFL Smart Kitchen — encoder feature extraction.

Extracts the StroMAE encoder representations for every clip in train/val/test
and saves them as one ``.npy`` file per session, for use in downstream tools
such as DLC2Action. This uses the generic dataset pipeline built into the
fine-tuning script (``extract_features: true``), unlike the tracking-JSON-based
per-individual extraction in ``extract_features_mammalps.py``.

Set the paths below, then run:
    python extract_features_esk.py
"""
import dataclasses

from stromae.config import RunConfig, example_config
from stromae.run import Run

VIDEO_PATH = "/path/to/esk/videos"
POSE_PATH = "/path/to/esk/pose"
ANNO_PATH = "/path/to/esk/annotations"
OUTPUT_DIR = "/path/to/output"
CHECKPOINT = "/path/to/checkpoint.pth"
FEATURES_OUTPUT = "/path/to/output/features"

CONFIG = example_config("esk_holo_body")  # or the path to your own YAML

run_cfg = RunConfig.from_file(CONFIG)

dataset_config = dataclasses.replace(
    run_cfg.dataset,
    video_path=VIDEO_PATH, pose_path=POSE_PATH, anno_path=ANNO_PATH,
)
training_config = dataclasses.replace(
    run_cfg.training,
    output_dir=OUTPUT_DIR,
    model="vit_large_patch16_224",
    resume=CHECKPOINT,
    extract_features=True,
    features_output=FEATURES_OUTPUT,
)

if __name__ == "__main__":
    Run(dataset=dataset_config, training=training_config).finetune()
