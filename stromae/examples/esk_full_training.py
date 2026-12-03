"""The EPFL Smart Kitchen — holo video + body pose.

Reuses the modality/head shape from the packaged esk_holo_body.yaml config (the single
source of truth for that shape) and overrides just the real paths and a few
hyperparameters below, then runs directly:
    python esk_full_training.py

For multi-GPU, launch the same file with torchrun:
    torchrun --nproc_per_node=<N> esk_full_training.py
"""
import dataclasses

from stromae.config import RunConfig, example_config
from stromae.run import Run

VIDEO_PATH = "/path/to/esk/videos"
POSE_PATH = "/path/to/esk/pose"
ANNO_PATH = "/path/to/esk/annotations"
OUTPUT_DIR = "/path/to/output"
PRETRAINED = "/path/to/videomae_epic.pth.tar"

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
    finetune=PRETRAINED,
    batch_size=8,
    update_freq=2,
    epochs=100,
    warmup_epochs=10,
    layer_decay=0.75,
    lr=8e-3,
    min_lr=8e-5,
    weight_decay=0.05,
    drop_path=0.1,
    clip_grad=1.0,
    aa="rand-m7-n4-mstd0.5-inc1",
    smoothing=0.1,
    color_jitter=0.4,
    dist_eval=True,
)

if __name__ == "__main__":
    Run(dataset=dataset_config, training=training_config).finetune()
