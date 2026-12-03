"""Example scripts and configs shipped with stromae.

``stromae-examples <dir>`` copies them into ``<dir>/examples`` and
``<dir>/configs`` so they can be edited.
"""
import argparse
import shutil
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CONFIGS = _HERE.parent / "configs"


def copy_examples(dest) -> Path:
    """Copy the example scripts and YAML configs into ``dest``; existing files are kept."""
    dest = Path(dest)
    for src_dir, pattern, sub in [(_HERE, "*.py", "examples"), (_CONFIGS, "*.yaml", "configs")]:
        (dest / sub).mkdir(parents=True, exist_ok=True)
        for src in sorted(src_dir.glob(pattern)):
            if src.name.startswith("__"):
                continue
            target = dest / sub / src.name
            if target.exists():
                print(f"skip (exists): {target}")
            else:
                shutil.copy2(src, target)
                print(f"wrote {target}")
    return dest


def cli_main():
    parser = argparse.ArgumentParser("stromae-examples", description=__doc__.splitlines()[0])
    parser.add_argument("dest", help="Directory to copy the examples and configs into")
    copy_examples(parser.parse_args().dest)
