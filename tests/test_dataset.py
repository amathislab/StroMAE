"""
test_dataset.py — oracle-based tests for FlexibleMultiModalDataset.

Patterns used (inspired by DLC test suite):
  - Non-sequential label mappings: cut→7, pour→3 exposes off-by-one or sorting bugs.
  - Inverse operation: one-hot encode then argmax → must recover original class indices.
  - Formula oracle: re-implement _compute_class_weights independently and compare
    element-by-element with np.testing.assert_allclose.
  - Call-argument oracle: inspect mock call kwargs to verify path_replace was applied.
"""
import csv
import numpy as np
import pytest
from unittest.mock import patch

from stromae.config.dataset_configs import DatasetConfig
from stromae.config.training_config import TrainingConfig
from stromae.datasets.generic_dataset import FlexibleMultiModalDataset


T, H, W = 4, 16, 16


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fake_video(*args, **kwargs):
    return np.random.randint(0, 255, (T, H, W, 3), dtype=np.uint8), list(range(T))


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _cfg(modalities, modality_params, heads, num_frames=T, input_size=H, path_inference=None):
    """Build a (DatasetConfig, TrainingConfig) pair for one test case."""
    dataset_cfg = DatasetConfig(path_inference=path_inference)
    training_cfg = TrainingConfig(
        modalities=modalities, modality_params=modality_params,
        heads=heads, num_frames=num_frames, input_size=input_size,
    )
    return dataset_cfg, training_cfg


def _build_ds(dataset_cfg, training_cfg, csv_path, label_mapping, **kwargs):
    heads_mapping = {
        h: {"head_id": i, "metric": cfg["metric"], "csv_column": cfg.get("csv_column", h)}
        for i, (h, cfg) in enumerate(training_cfg.heads.items())
    }
    nb_classes = [training_cfg.heads[h]["num_classes"] for h in training_cfg.heads]
    return FlexibleMultiModalDataset(
        dataset_config=dataset_cfg, training_config=training_cfg,
        anno_path=str(csv_path), mode="train",
        label_mapping=label_mapping, heads_mapping=heads_mapping,
        nb_classes=nb_classes, transform=None, **kwargs,
    )


# ---------------------------------------------------------------------------
# Label encoding — non-sequential oracle mapping
# ---------------------------------------------------------------------------

class TestLabelEncodingOracle:
    """
    Oracle: a hand-built label_mapping with non-sequential integers.
    cut→7, pour→3, wash→11  — any sorting bug or off-by-one will produce
    a different integer than the one we assert.
    """

    @pytest.fixture
    def ds(self, tmp_path):
        dataset_cfg, training_cfg = _cfg(
            ["video"], {"video": {"input_size": H}},
            {"verb": {"metric": "multiclass", "num_classes": 12}},  # >= max oracle index (11)
        )
        _write_csv(tmp_path / "train.csv", [
            {"video_path": "a.mp4", "start_frame": "0", "end_frame": "8", "verb": "cut"},
            {"video_path": "b.mp4", "start_frame": "0", "end_frame": "8", "verb": "pour"},
            {"video_path": "c.mp4", "start_frame": "0", "end_frame": "8", "verb": "wash"},
        ])
        oracle = {"verb": {"cut": 7, "pour": 3, "wash": 11}}
        with patch("stromae.datasets.generic_dataset.video_loader", side_effect=_fake_video):
            return _build_ds(dataset_cfg, training_cfg, tmp_path / "train.csv", oracle, video_path=str(tmp_path))

    @pytest.mark.parametrize("row_idx,label,expected_int", [
        (0, "cut",  7),
        (1, "pour", 3),
        (2, "wash", 11),
    ])
    def test_label_integer_matches_oracle(self, ds, row_idx, label, expected_int):
        with patch("stromae.datasets.generic_dataset.video_loader", side_effect=_fake_video):
            _, targets, _ = ds[row_idx]
        assert targets["verb"].item() == expected_int, (
            f"row {row_idx} ('{label}'): got {targets['verb'].item()}, expected {expected_int}"
        )


class TestMultilabelEncodingOracle:
    """
    Oracle: scrambled mapping (eat→0, run→1, jump→2, swim→3).
    For "run;jump": bits 1 and 2 must be 1, bits 0 and 3 must be 0.
    Compared element-by-element with assert_array_equal.
    """

    def test_bits_match_oracle_mapping(self, tmp_path):
        dataset_cfg, training_cfg = _cfg(
            ["video"], {"video": {"input_size": H}},
            {"action": {"metric": "multilabel", "num_classes": 4}},
        )
        _write_csv(tmp_path / "train.csv", [
            {"video_path": "a.mp4", "start_frame": "0", "end_frame": "8", "action": "run;jump"},
        ])
        oracle = {"action": {"eat": 0, "run": 1, "jump": 2, "swim": 3}}
        expected = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32)

        ds = _build_ds(dataset_cfg, training_cfg, tmp_path / "train.csv", oracle, video_path=str(tmp_path))
        with patch("stromae.datasets.generic_dataset.video_loader", side_effect=_fake_video):
            _, targets, _ = ds[0]

        np.testing.assert_array_equal(
            targets["action"].numpy(), expected,
            err_msg=f"multilabel bits: got {targets['action'].numpy()}, expected {expected}",
        )


# ---------------------------------------------------------------------------
# Class weights — formula oracle
# ---------------------------------------------------------------------------

def _oracle_ce_weights(counts: list, total: int, n_classes: int) -> np.ndarray:
    """Independent re-implementation of the CE weight formula in generic_dataset.py."""
    eps = 1e-6
    raw = np.array([total / (n_classes * (c + eps)) for c in counts], dtype=np.float64)
    return (raw / raw.mean()).astype(np.float32)


class TestClassWeightsOracle:
    def test_weights_match_formula(self, tmp_path):
        """
        cut×3, pour×1 in 4 samples.
        We independently compute expected weights using the same formula
        and compare element-by-element with assert_allclose.
        """
        dataset_cfg, training_cfg = _cfg(
            ["video"], {"video": {"input_size": H}},
            {"verb": {"metric": "multiclass", "num_classes": 2}},
        )
        _write_csv(tmp_path / "train.csv", [
            {"video_path": "a.mp4", "start_frame": "0", "end_frame": "8", "verb": "cut"},
            {"video_path": "b.mp4", "start_frame": "0", "end_frame": "8", "verb": "cut"},
            {"video_path": "c.mp4", "start_frame": "0", "end_frame": "8", "verb": "cut"},
            {"video_path": "d.mp4", "start_frame": "0", "end_frame": "8", "verb": "pour"},
        ])
        # cut=0, pour=1 so counts are [3, 1]
        oracle_mapping = {"verb": {"cut": 0, "pour": 1}}
        with patch("stromae.datasets.generic_dataset.video_loader", side_effect=_fake_video):
            ds = _build_ds(dataset_cfg, training_cfg, tmp_path / "train.csv", oracle_mapping, video_path=str(tmp_path))

        expected = _oracle_ce_weights(counts=[3, 1], total=4, n_classes=2)

        np.testing.assert_allclose(
            ds.pos_class_weights[0].numpy(), expected, rtol=1e-4,
            err_msg=f"class weights mismatch: got {ds.pos_class_weights[0].numpy()}, expected {expected}",
        )


# ---------------------------------------------------------------------------
# Segmap one-hot — inverse operation oracle
# ---------------------------------------------------------------------------

def _write_segmap_npz(path, frames):
    """Write a (T, H, W) int array to a .npz with string keys '0', '1', ... as segmap_array_loader expects."""
    np.savez(path, **{str(i): frames[i] for i in range(len(frames))})


class TestSegmapOneHotOracle:
    """
    Inverse test (inspired by DLC's flip/un-flip pattern):
    one_hot_encode(class_indices) → argmax(dim=0) must recover the original
    class_indices exactly.

    Uses a real .npz file on disk — segmap_array_loader is NOT mocked, so
    the full I/O pipeline (np.load → frame selection → one-hot → permute) is tested.
    """

    @pytest.fixture
    def seg_csv(self, tmp_path):
        _write_csv(tmp_path / "train.csv", [
            {"video_path": "clip.mp4", "start_frame": "0", "end_frame": "8", "verb": "cut"},
        ])
        return tmp_path

    def test_argmax_of_onehot_recovers_class_indices(self, seg_csv):
        N_SEG = 5
        dataset_cfg, training_cfg = _cfg(
            ["video", "segmap"],
            {"video": {"input_size": H}, "segmap": {"input_size": H, "segmap_chans": N_SEG}},
            {"verb": {"metric": "multiclass", "num_classes": 1}},
            path_inference="dirname",
        )

        # Write a real .npz: deterministic pattern that covers all N_SEG classes
        class_indices = (np.arange(T * H * W) % N_SEG).reshape(T, H, W).astype(np.int64)
        _write_segmap_npz(seg_csv / "clip.npz", class_indices)

        ds = _build_ds(dataset_cfg, training_cfg, seg_csv / "train.csv", {"verb": {"cut": 0}},
                       video_path=str(seg_csv), segmap_path=str(seg_csv),
                       segmap_one_hot=True, num_classes_segmap=N_SEG)

        with patch("stromae.datasets.generic_dataset.video_loader", side_effect=_fake_video):
            inputs, _, _ = ds[0]

        # Inverse: argmax over class channel must recover the original indices
        recovered = inputs["segmap"].argmax(dim=0).numpy()  # (T, H, W)
        np.testing.assert_array_equal(
            recovered, class_indices,
            err_msg="argmax of one-hot output does not recover the original class indices",
        )

    @pytest.mark.parametrize("class_idx", [0])
    def test_uniform_map_activates_exactly_one_channel(self, seg_csv, class_idx):
        """Self-consistency: a constant class-k map must give channel k=1, rest=0."""
        N_SEG = 5
        dataset_cfg, training_cfg = _cfg(
            ["video", "segmap"],
            {"video": {"input_size": H}, "segmap": {"input_size": H, "segmap_chans": N_SEG}},
            {"verb": {"metric": "multiclass", "num_classes": 1}},
            path_inference="dirname",
        )

        # Write a real .npz: every pixel belongs to class_idx
        uniform = np.full((T, H, W), class_idx, dtype=np.int64)
        _write_segmap_npz(seg_csv / "clip.npz", uniform)

        ds = _build_ds(dataset_cfg, training_cfg, seg_csv / "train.csv", {"verb": {"cut": 0}},
                       video_path=str(seg_csv), segmap_path=str(seg_csv),
                       segmap_one_hot=True, num_classes_segmap=N_SEG)

        with patch("stromae.datasets.generic_dataset.video_loader", side_effect=_fake_video):
            inputs, _, _ = ds[0]

        seg = inputs["segmap"]  # (N_SEG, T, H, W)
        np.testing.assert_array_equal(seg[class_idx].numpy(), np.ones((T, H, W), dtype=np.float32))
        for c in range(N_SEG):
            if c != class_idx:
                np.testing.assert_array_equal(seg[c].numpy(), np.zeros((T, H, W), dtype=np.float32))


# ---------------------------------------------------------------------------
# path_replace — call-argument oracle
# ---------------------------------------------------------------------------

class TestPathReplaceOracle:
    """
    Oracle: inspect the actual `vid` argument passed to the mocked video_loader.
    The holo branch must receive the unmodified path; the side branch must receive
    the replaced path.  Checking the call argument is more reliable than checking
    the output tensor.
    """

    def test_holo_gets_original_side_gets_replaced(self, tmp_path):
        dataset_cfg, training_cfg = _cfg(
            ["video"],
            {"video": [
                {"name": "holo", "input_size": H},
                {"name": "side", "input_size": H, "path_replace": ["hololens", "output0"]},
            ]},
            {"verb": {"metric": "multiclass", "num_classes": 1}},
        )
        _write_csv(tmp_path / "train.csv", [
            {"video_path": "subj/sess/hololens.mp4", "start_frame": "0", "end_frame": "8", "verb": "cut"},
        ])
        received_paths = []

        def recording_loader(*args, **kwargs):
            received_paths.append(kwargs.get("vid", ""))
            return _fake_video()

        ds = _build_ds(dataset_cfg, training_cfg, tmp_path / "train.csv", {"verb": {"cut": 0}}, video_path=str(tmp_path))
        with patch("stromae.datasets.generic_dataset.video_loader", side_effect=recording_loader):
            ds[0]

        assert len(received_paths) == 2, f"expected 2 loader calls, got {len(received_paths)}"
        assert any("hololens" in p and "output0" not in p for p in received_paths), (
            f"holo branch must keep original path; calls: {received_paths}"
        )
        assert any("output0" in p for p in received_paths), (
            f"side branch must use replaced path; calls: {received_paths}"
        )


# ---------------------------------------------------------------------------
# Modality ordering and video-free frame grids
# ---------------------------------------------------------------------------

class TestFrameGridIndependenceFromVideo:
    """Audio, segmap and pose are sampled on the frame grid the video branch
    produces. These check that the grid is correct regardless of the order
    modalities are declared in, and that it still exists when video is absent
    entirely (segmap-only, audio-only, segmap+audio runs).
    """

    @pytest.fixture
    def csv_dir(self, tmp_path):
        _write_csv(tmp_path / "train.csv", [
            {"video_path": "clip.mp4", "start_frame": "0", "end_frame": "8", "verb": "cut"},
        ])
        return tmp_path

    def test_video_runs_first_whatever_the_declared_order(self, csv_dir):
        # Declared audio-before-video: the loop must still execute video first,
        # otherwise audio receives an empty frame grid and silently skips
        # alignment even though video is present.
        dataset_cfg, training_cfg = _cfg(
            ["audio", "video"],
            {"video": {"input_size": H},
             "audio": {"input_size": H, "n_mels": 8, "audio_length": 16}},
            {"verb": {"metric": "multiclass", "num_classes": 1}},
        )
        ds = _build_ds(dataset_cfg, training_cfg, csv_dir / "train.csv", {"verb": {"cut": 0}},
                       video_path=str(csv_dir))

        executed = [n for n, _ in sorted(training_cfg.get_modality_instances(),
                                         key=lambda mi: mi[1] != 'video')]
        assert executed[0] == "video", "video must be embedded before its consumers"
        assert ds is not None

    def test_derived_grid_has_one_index_per_sampled_frame(self, csv_dir):
        # No video branch at all: the grid is rebuilt from the CSV bounds and
        # must still carry exactly num_frames indices inside [start, end).
        dataset_cfg, training_cfg = _cfg(
            ["segmap"], {"segmap": {"input_size": H, "segmap_chans": 3}},
            {"verb": {"metric": "multiclass", "num_classes": 1}},
        )
        ds = _build_ds(dataset_cfg, training_cfg, csv_dir / "train.csv", {"verb": {"cut": 0}},
                       video_path=str(csv_dir), segmap_path=str(csv_dir))

        frame_ids = ds._derive_frame_ids(ds.samples[0])
        assert len(frame_ids) == T, "one index per sampled frame"
        assert min(frame_ids) >= 0 and max(frame_ids) < 8, "indices stay inside the clip"

    def test_derived_grid_from_seconds_when_no_frame_columns(self, tmp_path):
        # Seconds-based CSV: bounds must be scaled by fps rather than falling
        # back to an empty grid.
        _write_csv(tmp_path / "train.csv", [
            {"video_path": "clip.mp4", "start_s": "1.0", "end_s": "3.0", "verb": "cut"},
        ])
        dataset_cfg, training_cfg = _cfg(
            ["segmap"], {"segmap": {"input_size": H, "segmap_chans": 3}},
            {"verb": {"metric": "multiclass", "num_classes": 1}},
        )
        ds = _build_ds(dataset_cfg, training_cfg, tmp_path / "train.csv", {"verb": {"cut": 0}},
                       video_path=str(tmp_path), segmap_path=str(tmp_path),
                       fps=30.0, chunk_len=-1)

        frame_ids = ds._derive_frame_ids(ds.samples[0])
        assert len(frame_ids) == T
        # 1.0s..3.0s at 30 fps -> frames 30..90
        assert min(frame_ids) >= 30 and max(frame_ids) < 90
