"""Load the trained TransLab and U-Net models once on one device."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .inference import LIQUID_SIZE, Pour


RUNTIME = Path(__file__).resolve().with_name("_runtime")
DEFAULT_TRANSLAB = RUNTIME / "translab.pth"
DEFAULT_UNET = RUNTIME / "unet.pth"
DEFAULT_CONFIG = RUNTIME / "translab.yaml"


def model_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--translab", type=Path, default=DEFAULT_TRANSLAB)
    parser.add_argument("--translab-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--unet", type=Path, default=DEFAULT_UNET)
    parser.add_argument("--device", default="cuda:0")


class Models:
    def __init__(self, translab: Path, translab_config: Path, unet: Path, device: str):
        import torch
        from torchvision import transforms
        for path in (translab, translab_config, unet):
            if not path.is_file():
                raise FileNotFoundError(f"{path}. Stage the assets with prepare_runtime.py.")
        from ._runtime.segmentron.config import cfg
        from ._runtime.segmentron.models.model_zoo import get_segmentation_model
        from ._runtime.unet import UNet

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu for local validation.")
        cfg.update_from_file(str(translab_config))
        cfg.PHASE = "test"
        cfg.TEST.TEST_MODEL_PATH = ""
        self.glass_model = get_segmentation_model()
        self.glass_model.load_state_dict(torch.load(translab, map_location="cpu", weights_only=True))
        self.glass_model.to(self.device).eval()
        self.glass_transform = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize(cfg.DATASET.MEAN, cfg.DATASET.STD),
        ])

        self.liquid_model = UNet(n_channels=3, n_classes=1)
        self.liquid_model.load_state_dict(torch.load(unet, map_location="cpu", weights_only=True))
        self.liquid_model.to(self.device).eval()

    def glass_mask(self, frame):
        height, width = frame.shape[:2]
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        scaled = rgb.resize((1024, max(1, round(height * 1024 / width))), Image.Resampling.BILINEAR)
        tensor = self.glass_transform(scaled)[None].to(self.device)
        with self.torch.inference_mode():
            logits, _ = self.glass_model.evaluate(tensor)
            mask = (logits[0].argmax(dim=0) == 1).cpu().numpy().astype(np.uint8)
        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    def liquid_mask(self, crop):
        bgr = cv2.resize(crop, LIQUID_SIZE)
        tensor = self.torch.from_numpy(bgr).permute(2, 0, 1)[None]
        tensor = tensor.to(self.device, dtype=self.torch.float32)
        with self.torch.inference_mode():
            return (self.liquid_model(tensor)[0, 0] > 0.5).cpu().numpy()

    def new_pour(self, diagnostics=False):
        return Pour(self.glass_mask, self.liquid_mask, diagnostics)
