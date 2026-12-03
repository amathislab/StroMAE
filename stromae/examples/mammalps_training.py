"""MammAlps SNP — video + audio + segmentation map.

Reuses the modality/head shape from the packaged mammalps_vas.yaml config (the single
source of truth for that shape) and overrides just the real paths and a few
hyperparameters below, then runs directly:
    python mammalps_training.py

For multi-GPU, launch the same file with torchrun:
    torchrun --nproc_per_node=<N> mammalps_training.py
"""
import dataclasses

from stromae.config import RunConfig, example_config
from stromae.run import Run

VIDEO_PATH = "/path/to/snp/clips"
AUDIO_PATH = "/path/to/snp/audios"
SEGMAP_PATH = "/path/to/snp/segmaps"
ANNO_PATH = "/path/to/snp/annotations"
OUTPUT_DIR = "/path/to/output"
PRETRAINED = "/path/to/vit_b_hybrid_pt_800e.pth"

CONFIG = example_config("mammalps_vas")  # or the path to your own YAML

run_cfg = RunConfig.from_file(CONFIG)

dataset_config = dataclasses.replace(
    run_cfg.dataset,
    video_path=VIDEO_PATH, audio_path=AUDIO_PATH, segmap_path=SEGMAP_PATH, anno_path=ANNO_PATH,
)
training_config = dataclasses.replace(
    run_cfg.training,
    output_dir=OUTPUT_DIR,
    model="vit_base_patch16_224",
    finetune=PRETRAINED,
    batch_size=2,
    update_freq=2,
    epochs=150,
    warmup_epochs=20,
    layer_decay=0.8,
    lr=8e-4,
    min_lr=8e-6,
    warmup_lr=1.6e-4,
    weight_decay=0.001,
    drop_path=0.2,
    head_drop_rate=0.2,
    clip_grad=1.0,
    aa="rand-m4-n4-w1-mstd1.0",
    smoothing=0,
    color_jitter=0,
    balancing_sampling=True,
    balancing_sampling_smoothing=1e-5,
    dist_eval=True,
)

if __name__ == "__main__":
    Run(dataset=dataset_config, training=training_config).finetune()
