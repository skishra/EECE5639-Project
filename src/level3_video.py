"""Render a short demo video of the level 3 (fracture-only RF-DETR) checkpoint.

For each random fracture-positive test X-ray:
  1. show the plain X-ray for 1 second ("Running model..."),
  2. run the model and show the ground-truth box (green) and the predicted
     box (red) with its confidence,
  3. move on to the next image.

Usage (from the project root):
    .venv/bin/python src/level3_video.py
    .venv/bin/python src/level3_video.py --seconds 15 --out output/level3_demo.mp4
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from rfdetr import RFDETRMedium

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "GRAZPEDWRI-DX.fracture-only"
CHECKPOINT = ROOT / "output" / "rfdetr_fracture_only" / "checkpoint_9.ckpt"

SIZE = 720            # output frame is SIZE x SIZE
FPS = 30
WAIT_S = 1.0          # plain X-ray before the result appears
RESULT_S = 2.0        # time the boxes stay on screen
GT_COLOR = (80, 220, 80)     # BGR green
PRED_COLOR = (60, 60, 240)   # BGR red


def load_split(split):
    split_dir = DATASET_DIR / split
    coco = json.loads((split_dir / "_annotations.coco.json").read_text())
    boxes = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        boxes.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    return [(split_dir / im["file_name"], np.array(boxes[im["id"]], dtype=float))
            for im in coco["images"] if im["id"] in boxes]


def put_label(img, text, org, color, scale=0.6):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, 2)
    x, y = int(org[0]), int(max(org[1], th + base + 2))
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 6, y + 2), color, -1)
    cv2.putText(img, text, (x + 3, y - base), font, scale, (255, 255, 255), 2, cv2.LINE_AA)


def header(img, text, sub=None):
    cv2.rectangle(img, (0, 0), (SIZE, 44), (20, 20, 20), -1)
    cv2.putText(img, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        (tw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.putText(img, sub, (SIZE - tw - 14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (190, 190, 190), 1, cv2.LINE_AA)


def legend(img):
    y = SIZE - 16
    cv2.rectangle(img, (0, SIZE - 40), (SIZE, SIZE), (20, 20, 20), -1)
    for x, color, text in ((14, GT_COLOR, "ground truth"), (200, PRED_COLOR, "prediction")):
        cv2.rectangle(img, (x, y - 14), (x + 22, y + 2), color, 3)
        cv2.putText(img, text, (x + 32, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)


def letterbox(image):
    """Fit the image into a SIZE x SIZE canvas (between header and legend)."""
    h, w = image.shape[:2]
    area_top, area_h = 44, SIZE - 44 - 40
    scale = min(SIZE / w, area_h / h)
    nw, nh = int(w * scale), int(h * scale)
    canvas = np.zeros((SIZE, SIZE, 3), np.uint8)
    ox, oy = (SIZE - nw) // 2, area_top + (area_h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, scale, ox, oy


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=15)
    p.add_argument("--split", default="test")
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", type=Path, default=ROOT / "output" / "level3_demo.mp4")
    args = p.parse_args()

    per_image = WAIT_S + RESULT_S
    n_images = max(1, round(args.seconds / per_image))
    samples = random.Random(args.seed).sample(load_split(args.split), n_images)

    model = RFDETRMedium.from_checkpoint(str(CHECKPOINT))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"avc1"), FPS, (SIZE, SIZE))
    if not writer.isOpened():  # fall back if this OpenCV build lacks H.264
        writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (SIZE, SIZE))

    for i, (path, gt) in enumerate(samples, 1):
        image = cv2.imread(str(path))
        base, scale, ox, oy = letterbox(image)
        title = f"Level 3 - checkpoint 9   X-ray {i}/{n_images}"

        # 1) plain X-ray while "the model runs"
        frame = base.copy()
        header(frame, title, "running model...")
        legend(frame)
        for _ in range(int(WAIT_S * FPS)):
            writer.write(frame)

        # 2) run the model, draw ground truth and prediction
        det = model.predict(str(path), threshold=args.threshold)
        frame = base.copy()
        to_px = lambda b: (int(b[0] * scale + ox), int(b[1] * scale + oy),
                           int(b[2] * scale + ox), int(b[3] * scale + oy))
        for b, conf in zip(det.xyxy, det.confidence):
            x1, y1, x2, y2 = to_px(b)
            cv2.rectangle(frame, (x1, y1), (x2, y2), PRED_COLOR, 3)
            put_label(frame, f"pred {conf:.2f}", (x1, y1 - 4), PRED_COLOR)
        for b in gt:
            x1, y1, x2, y2 = to_px(b)
            cv2.rectangle(frame, (x1, y1), (x2, y2), GT_COLOR, 2)
            put_label(frame, "fracture", (x1, y2 + 22), GT_COLOR)
        sub = f"{len(det)} predicted / {len(gt)} true"
        header(frame, title, sub)
        legend(frame)
        for _ in range(int(RESULT_S * FPS)):
            writer.write(frame)
        print(f"[{i}/{n_images}] {path.name}: {sub}")

    writer.release()
    print("saved", args.out)


if __name__ == "__main__":
    main()
