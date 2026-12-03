"""
test_imports.py — every stromae module imports with the real dependencies.

conftest.py replaces `timm` with a mock, so in-process imports never touch the
real dependency stack. These tests import in a fresh interpreter instead, which
catches undeclared or broken dependencies (e.g. tensorboardX 2.4 needing `six`)
before a user hits them in `stromae-finetune`.
"""
import pkgutil
import subprocess
import sys

import pytest
import stromae

MODULES = sorted(m.name for m in pkgutil.walk_packages(stromae.__path__, "stromae."))


def _import_in_subprocess(module):
    return subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True, text=True,
    )


if _import_in_subprocess("timm").returncode != 0:
    pytest.skip("real timm not installed", allow_module_level=True)


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    result = _import_in_subprocess(module)
    assert result.returncode == 0, result.stderr.strip().splitlines()[-1]


CHECK_FINETUNE_CALL = """
import inspect, sys
import stromae.finetuning as f
from stromae.config.dataset_configs import DatasetConfig
from stromae.config.training_config import TrainingConfig
from stromae.run import Run

sig = inspect.signature(f.main)
f.main = lambda *args, **kwargs: sig.bind(*args, **kwargs) and {}
Run(DatasetConfig(), TrainingConfig(output_dir=sys.argv[1])).finetune()
"""


def test_run_finetune_call_matches_real_main(tmp_path):
    # test_run.py fakes main(), so it cannot notice when the real signature drifts
    result = subprocess.run(
        [sys.executable, "-c", CHECK_FINETUNE_CALL, str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr.strip().splitlines()[-1]


def test_inference_autocast_falls_back_to_fp16_without_bf16():
    """V100s have no bf16 kernels: validation/feature extraction must use fp16
    there (conv3d in bf16 fails with 'too many resources requested for launch')."""
    code = (
        "import torch\n"
        "from stromae.model.engine_for_finetuning import _inference_autocast_dtype as f\n"
        "torch.cuda.get_device_capability = lambda d=None: (7, 0)  # V100\n"
        "assert f('cuda') is torch.float16 and f(torch.device('cuda', 0)) is torch.float16\n"
        "assert f('cpu') is torch.bfloat16\n"
        "torch.cuda.get_device_capability = lambda d=None: (9, 0)  # H100\n"
        "assert f('cuda') is torch.bfloat16\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
