"""Per-tracked-individual StroMAE feature extraction for MammAlps.

Walks a directory of JSON tracking files, crops each tracked animal out of
the corresponding video, runs it through a StroMAE encoder, and saves one
dense, frame-interpolated ``.npy`` feature file per track.

Set the paths below, then run:
    python extract_features_mammalps.py

For ChimpACT, or for the video+audio MammAlps checkpoint, call
``extract_features`` (from ``stromae.feature_extraction``) with
``dataset="chimpact"`` or ``modality="audio"`` respectively.
"""

from stromae.feature_extraction import extract_features

DATA_PATH = "/path/to/dense_annotations"  # directory of JSON tracking files
VIDEO_PATH = "/path/to/raw_videos"
OUTPUT_DIR = "/path/to/save/features"
CKPT_PATH = "/path/to/checkpoint.pth"  # optional, omit for random init

configs = dict(
    data_path=DATA_PATH,
    video_path=VIDEO_PATH,
    output_dir=OUTPUT_DIR,
    ckpt_path=CKPT_PATH,
    model="vit_large_patch16_224",
    nb_classes=[31, 78],
    num_frames=16,
)

if __name__ == "__main__":
    extract_features(configs, dataset="mammalps", modality="video")
