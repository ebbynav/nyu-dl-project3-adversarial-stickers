"""Display and optionally record live ImageNet top-five predictions."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf-cache"))

import cv2
import torch
from PIL import Image
from timm.data import ImageNetInfo
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from advpatch.data import IMAGE_SIZE, RESIZE_SIZE, TOASTER, to_float
from advpatch.models import DISPLAY, MODEL_ZOO, get_device, load_model

WINDOW = "Project 3 webcam demo"


def classify(frame, model, device, labels):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    resized = TF.resize(image, RESIZE_SIZE, interpolation=InterpolationMode.BICUBIC)
    crop = TF.center_crop(resized, IMAGE_SIZE)
    pixels = to_float(TF.pil_to_tensor(crop).unsqueeze(0), device)
    probabilities = model(pixels).softmax(dim=1)[0]
    scores, indices = probabilities.topk(5)
    top_five = [(labels.index_to_description(i).split(",")[0], p)
                for i, p in zip(indices.tolist(), scores.tolist(), strict=True)]
    return crop, top_five, probabilities[TOASTER].item()


def annotate(crop, top_five, toaster_score, model_name, recording):
    import numpy as np

    panel = np.full((448, 828, 3), 24, dtype=np.uint8)
    crop_bgr = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR)
    panel[:, :448] = cv2.resize(crop_bgr, (448, 448), interpolation=cv2.INTER_NEAREST)

    def label(text, y, color=(230, 230, 230), scale=0.55):
        cv2.putText(panel, text, (468, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    label(DISPLAY.get(model_name, model_name), 42, scale=0.8)
    label("ImageNet top 5", 78)
    for rank, (name, score) in enumerate(top_five, start=1):
        color = (100, 225, 100) if rank == 1 else (230, 230, 230)
        label(f"{rank}. {name[:27]}  {score:.1%}", 116 + 39 * (rank - 1), color)
    label(f"Toaster probability  {toaster_score:.1%}", 337)
    label("R  Record / pause     Q  Quit", 410)
    if recording:
        label("REC", 378, (100, 100, 255))
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_ZOO, default="resnet50")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--source", type=Path, help="Read a saved video instead of the webcam.")
    parser.add_argument("--record", type=Path, help="Output .mp4. Press R to start or pause recording.")
    parser.add_argument("--headless", action="store_true", help="Record an entire saved video without a window.")
    args = parser.parse_args()
    if args.headless and not (args.source and args.record):
        parser.error("--headless requires --source and --record")
    if args.record and (args.record.suffix.lower() != ".mp4" or args.record.exists()):
        parser.error("--record must be a new .mp4 file")

    device = get_device()
    print(f"Loading {args.model} on {device}", flush=True)
    model = load_model(args.model, device)
    labels = ImageNetInfo()
    capture = cv2.VideoCapture(str(args.source) if args.source else args.camera)
    writer = None
    recording = args.headless
    frame_period = 1 / 15
    next_frame = None
    try:
        if not capture.isOpened():
            raise RuntimeError("Could not open the video source. For a webcam, check Camera permission and --camera.")
        source_fps = capture.get(cv2.CAP_PROP_FPS) or 15
        with torch.inference_mode():
            while True:
                ok, frame = capture.read()
                if not ok:
                    if args.source:
                        break
                    raise RuntimeError("The webcam stopped returning frames.")
                crop, top_five, toaster_score = classify(frame, model, device, labels)
                panel = annotate(crop, top_five, toaster_score, args.model, recording)
                if recording:
                    if writer is None:
                        args.record.parent.mkdir(parents=True, exist_ok=True)
                        height, width = panel.shape[:2]
                        fps = source_fps if args.source else 15
                        writer = cv2.VideoWriter(str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                                 (width, height))
                        if not writer.isOpened():
                            raise RuntimeError(f"Could not open recording output: {args.record}")
                        print(f"Recording to {args.record}", flush=True)
                    if args.source:
                        writer.write(panel)
                    else:
                        now = time.monotonic()
                        if next_frame is None:
                            next_frame = now
                        while next_frame <= now:
                            writer.write(panel)
                            next_frame += frame_period
                if args.headless:
                    continue
                cv2.imshow(WINDOW, panel)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r") and args.record:
                    recording = not recording
                    next_frame = None
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()
    if writer is not None:
        print(f"Saved {args.record}")


if __name__ == "__main__":
    main()
