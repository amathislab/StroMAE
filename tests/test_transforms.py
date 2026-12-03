"""
test_transforms.py — oracle-based tests for the video transform pipeline.

Patterns used (inspired by DLC test suite):
  - Formula oracle: compute expected pixel value analytically and compare
    with np.testing.assert_allclose to a specific tolerance.
  - Inverse operation: normalize → denormalize must recover original tensor
    element-by-element with torch.allclose.
  - Spatial oracle: hand-slice the expected crop region from a known-content
    frame and compare pixel-by-pixel with the CenterCrop output.
"""
import numpy as np
import pytest
import torch
from PIL import Image

from stromae.transforms.video_transforms import (
    Compose,
    CenterCropVideo,
    NormalizeVideo,
    ResizeVideo,
    ToTensorVideo,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _solid_frames(n, h, w, value):
    arr = np.full((h, w, 3), value, dtype=np.uint8)
    return [Image.fromarray(arr)] * n


def _random_frames(n=4, h=64, w=64):
    rng = np.random.default_rng(42)
    return [Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)) for _ in range(n)]


# ---------------------------------------------------------------------------
# ToTensorVideo — pixel value formula oracle
# ---------------------------------------------------------------------------

class TestToTensorVideoOracle:
    """
    Oracle: pixel value p maps to exactly p/255.
    We compute the expected value analytically and compare with assert_allclose.
    """

    @pytest.mark.parametrize("pixel,expected", [
        (0,   0.0),
        (255, 1.0),
        (128, 128 / 255),
        (200, 200 / 255),
    ])
    def test_pixel_value_matches_formula(self, pixel, expected):
        out = ToTensorVideo()(_solid_frames(2, 32, 32, (pixel, pixel, pixel)))
        np.testing.assert_allclose(
            out.mean().item(), expected, atol=1 / 255,
            err_msg=f"pixel {pixel}: got {out.mean().item():.6f}, expected {expected:.6f}",
        )


# ---------------------------------------------------------------------------
# NormalizeVideo — formula oracle + inverse operation
# ---------------------------------------------------------------------------

class TestNormalizeVideoOracle:
    """
    Oracle: NormalizeVideo maps x → (x - mean) / std.
    For known inputs we compute the expected output analytically.
    """

    @pytest.mark.parametrize("pixel,mean,std,expected", [
        (255, 0.5, 0.5, 1.0),    # white: (1.0 - 0.5) / 0.5 = 1.0
        (0,   0.5, 0.5, -1.0),   # black: (0.0 - 0.5) / 0.5 = -1.0
        (200, 0.5, 0.5, (200 / 255 - 0.5) / 0.5),  # analytical
    ])
    def test_normalized_value_matches_formula(self, pixel, mean, std, expected):
        frames = _solid_frames(2, 32, 32, (pixel, pixel, pixel))
        x = ToTensorVideo()(frames)
        out = NormalizeVideo(mean=[mean, mean, mean], std=[std, std, std])(x)
        np.testing.assert_allclose(
            out.mean().item(), expected, atol=1e-4,
            err_msg=f"pixel {pixel}: got {out.mean().item():.6f}, expected {expected:.6f}",
        )

    def test_normalize_is_invertible(self):
        """Inverse operation: normalize then denormalize must recover the original tensor."""
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        torch.manual_seed(0)
        x = torch.rand(4, 3, 32, 32)
        norm   = NormalizeVideo(mean=mean, std=std)
        denorm = NormalizeVideo(mean=[-m / s for m, s in zip(mean, std)],
                                std=[1 / s for s in std])
        recovered = denorm(norm(x))
        np.testing.assert_allclose(
            recovered.numpy(), x.numpy(), atol=1e-5,
            err_msg="normalize → denormalize did not recover the original tensor",
        )

    def test_per_channel_means_are_correct(self):
        """Each channel is normalized independently; verify channel 0 vs channel 1 differ."""
        mean = [0.1, 0.5, 0.9]
        std  = [1.0, 1.0, 1.0]
        # All channels start at 0.5, but different means shift them differently
        x = torch.full((4, 3, 16, 16), 0.5)
        out = NormalizeVideo(mean=mean, std=std)(x)
        # channel i should be 0.5 - mean[i]
        for i, m in enumerate(mean):
            expected = 0.5 - m
            np.testing.assert_allclose(
                out[:, i, :, :].mean().item(), expected, atol=1e-5,
                err_msg=f"channel {i}: got {out[:, i].mean().item():.6f}, expected {expected:.6f}",
            )


# ---------------------------------------------------------------------------
# CenterCropVideo — spatial oracle
# ---------------------------------------------------------------------------

class TestCenterCropVideoOracle:
    """
    Spatial oracle: hand-construct a frame with known-position content,
    compute the expected crop slice analytically, then compare pixel-by-pixel.
    """

    def test_crop_matches_hand_sliced_region(self):
        """
        64×64 frame where position (r, c) has value (r + c) % 256.
        Center crop to 32×32 = rows [16:48], cols [16:48].
        Compare crop output against manual numpy slice.
        """
        H, W, crop = 64, 64, 32
        frame_np = np.fromfunction(lambda r, c: (r + c) % 256, (H, W), dtype=np.int32).astype(np.uint8)
        frame_rgb = np.stack([frame_np, frame_np, frame_np], axis=-1)
        frames = [Image.fromarray(frame_rgb)] * 2

        out = Compose([CenterCropVideo(crop), ToTensorVideo()])(frames)

        # Oracle: manual center slice
        r0 = (H - crop) // 2  # = 16
        c0 = (W - crop) // 2  # = 16
        expected_np = frame_np[r0:r0 + crop, c0:c0 + crop].astype(np.float32) / 255.0
        expected = torch.from_numpy(expected_np)  # (32, 32)

        # out is (T, C, H, W) or (C, T, H, W) — check channel 0 of first frame
        if out.dim() == 4 and out.shape[0] == 2:  # (T, C, H, W)
            got = out[0, 0]
        else:  # (C, T, H, W)
            got = out[0, 0]

        np.testing.assert_allclose(
            got.numpy(), expected.numpy(), atol=1 / 255,
            err_msg="CenterCrop output does not match the expected hand-sliced region",
        )



# ---------------------------------------------------------------------------
# Full pipeline — end-to-end formula oracle
# ---------------------------------------------------------------------------

class TestFullPipelineOracle:
    """
    Formula oracle for the full pipeline: pixel p → resize → crop → tensor → normalize.
    For a solid-colour clip with uniform value p, the output is (p/255 - mean) / std
    regardless of spatial operations (they preserve uniform colour).
    """

    @pytest.mark.parametrize("pixel,mean,std", [
        (200, 0.5, 0.5),
        (128, 0.485, 0.229),
        (50,  0.456, 0.224),
    ])
    def test_solid_clip_formula_end_to_end(self, pixel, mean, std):
        expected = (pixel / 255.0 - mean) / std
        pipeline = Compose([
            ResizeVideo(32, interpolation=3),
            CenterCropVideo(32),
            ToTensorVideo(),
            NormalizeVideo(mean=[mean, mean, mean], std=[std, std, std]),
        ])
        out = pipeline(_solid_frames(4, 64, 64, (pixel, pixel, pixel)))
        np.testing.assert_allclose(
            out.mean().item(), expected, atol=1e-3,
            err_msg=f"pixel {pixel}: pipeline gave {out.mean().item():.5f}, expected {expected:.5f}",
        )

    def test_no_nan_or_inf_on_seeded_random_input(self):
        pipeline = Compose([
            ResizeVideo(32, interpolation=3),
            CenterCropVideo(32),
            ToTensorVideo(),
            NormalizeVideo(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        out = pipeline(_random_frames(4, 64, 64))
        assert not torch.isnan(out).any(), "NaN in pipeline output"
        assert not torch.isinf(out).any(), "Inf in pipeline output"

