"""Export the existing TransLab and U-Net checkpoints for the offline Windows build."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from liquid_level.inference import LIQUID_SIZE
from liquid_level.local_models import ARTIFACTS
from liquid_level.models import RUNTIME, Models, model_arguments


class GlassLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, frames):
        return self.model(frames)[0][0]


def export(models, target):
    from liquid_level._runtime.segmentron.config import cfg

    if cfg.TEST.SCALES != [1.0]:
        raise ValueError("The offline TransLab export expects a single inference scale of 1.0")

    original_pool = F.avg_pool2d

    def trace_pool(image, kernel_size, *args, **kwargs):
        if isinstance(kernel_size, torch.Tensor) and not args and not kwargs:
            # FusHead pools one square window. Reduce that same window with dynamic axes.
            return image[..., :kernel_size].mean(dim=(-2, -1), keepdim=True)
        return original_pool(image, kernel_size, *args, **kwargs)

    torch.set_num_threads(4)
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=target) as temporary:
        stage = Path(temporary)
        common = {"opset_version": 17, "dynamo": False, "input_names": ["image"]}
        with torch.inference_mode(), patch.object(F, "avg_pool2d", trace_pool):
            torch.onnx.export(
                GlassLogits(models.glass_model).eval(), torch.zeros(1, 3, 576, 1024),
                str(stage / "translab.onnx"), output_names=["logits"],
                dynamic_axes={"image": {2: "height"}, "logits": {2: "height"}}, **common,
            )
            width, height = LIQUID_SIZE
            torch.onnx.export(
                models.liquid_model, torch.zeros(1, 3, height, width),
                str(stage / "unet.onnx"), output_names=["probabilities"], **common,
            )
        (stage / "normalization.json").write_text(
            json.dumps({"mean": list(cfg.DATASET.MEAN), "std": list(cfg.DATASET.STD)}),
            encoding="utf-8",
        )
        for file in stage.iterdir():
            file.replace(target / file.name)
    reference = RUNTIME / "reference"
    for name in ("empty_cup_0.jpg", "rgb_90.jpg"):
        if (reference / name).is_file():
            (target / "reference").mkdir(exist_ok=True)
            shutil.copyfile(reference / name, target / "reference" / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.set_defaults(device="cpu")
    parser.add_argument("--output", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    if args.device != "cpu":
        parser.error("Export uses the CPU model instance")
    export(Models(args.translab, args.translab_config, args.unet, args.device), args.output)
    print(f"Exported both models to {args.output}")


if __name__ == "__main__":
    main()
