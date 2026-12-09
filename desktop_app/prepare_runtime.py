"""Stage the GPU model runtime and reference images inside this app folder."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


APP_DIR = Path(__file__).resolve().parent
RUNTIME = APP_DIR / "liquid_level/_runtime"

# Stage only the modules needed to load the two models. Training stays in its source tree.
TRANSLAB_ROOT = "Segment_Transparent_Objects"
PACKAGE = f"{TRANSLAB_ROOT}/segmentron"
ASSETS = {
    f"{TRANSLAB_ROOT}/configs/trans10K/translab_bs4.yaml": "translab.yaml",
    f"{TRANSLAB_ROOT}/workdirs/translab-scratch-16ep-2026-12-08.HzI2Mk/16.pth": "translab.pth",
    "logs/waterline-cut-30plus30-2026-12-07.gMsR6M/unet/"
    "transparent_liquid_segmentation_unet_150x300_epoch_10_20261207_18_10_29": "unet.pth",
    f"{TRANSLAB_ROOT}/LICENSE": "segmentron/LICENSE",
    "LICENSE": "unet/LICENSE",
}
REFERENCE_DIRS = (
    "data/old_dataset/pouring_training_videos/transparent/video_10",
    "data/datasets/pouring_training_videos/transparent/video_10",
)
REFERENCE_IMAGES = ("empty_cup_0.jpg", "rgb_90.jpg")
SEGMENTRON_FILES = (
    "__init__.py",
    "modules/__init__.py",
    "modules/basic.py",
    "modules/batch_norm.py",
    "modules/module.py",
    "utils/__init__.py",
    "utils/distributed.py",
    "utils/download.py",
    "utils/filesystem.py",
    "utils/registry.py",
)


def stage(source: Path, target: Path):
    if target.exists():
        raise FileExistsError(f"A runtime already exists at {target}")

    files = dict(ASSETS)
    for folder in ("config", "data", "models"):
        for path in (source / PACKAGE / folder).rglob("*.py"):
            files[str(path.relative_to(source))] = str(path.relative_to(source / TRANSLAB_ROOT))
    for name in SEGMENTRON_FILES:
        files[f"{PACKAGE}/{name}"] = f"segmentron/{name}"
    for name in ("__init__.py", "unet_model.py", "unet_parts.py"):
        files[f"scripts/unet/{name}"] = f"unet/{name}"
    reference = next(
        (source / folder for folder in REFERENCE_DIRS
         if all((source / folder / name).is_file() for name in REFERENCE_IMAGES)),
        None,
    )
    if reference is not None:
        for name in REFERENCE_IMAGES:
            files[str((reference / name).relative_to(source))] = f"reference/{name}"

    with TemporaryDirectory(prefix=".runtime-", dir=target.parent) as work:
        staged = Path(work) / "runtime"
        for name, destination in files.items():
            output = staged / destination
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, output)
        (staged / "__init__.py").touch()
        model_zoo = staged / "segmentron/models/model_zoo.py"
        code = model_zoo.read_text()
        # Resolve this upstream absolute import within the staged package.
        model_zoo.write_text(code.replace("from segmentron.utils.registry", "from ..utils.registry"))
        staged.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=APP_DIR.parent,
                        help="Model checkout with the trained checkpoints")
    args = parser.parse_args()
    try:
        stage(args.source.resolve(), RUNTIME)
    except OSError as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Staged GPU runtime in {RUNTIME}")


if __name__ == "__main__":
    main()
