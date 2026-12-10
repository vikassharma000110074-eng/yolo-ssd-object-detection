import argparse, time, csv
from pathlib import Path
import cv2
import torch
import pandas as pd
from ultralytics import YOLO
from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def get_images(path):
    p = Path(path)
    if p.is_file():
        return [p] if p.suffix.lower() in IMAGE_EXTS else []
    return sorted(x for x in p.rglob("*") if x.suffix.lower() in IMAGE_EXTS)

def draw_boxes(image, boxes, labels, scores, color):
    out = image.copy()
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        caption = f"{label} {score:.2f}"
        cv2.putText(out, caption, (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out

def main():
    ap = argparse.ArgumentParser(description="Compare YOLOv8n and SSD300 on images.")
    ap.add_argument("--input", required=True, help="Image file or directory")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but CUDA is not available in this PyTorch installation.")

    out = Path(args.output)
    yolo_dir, ssd_dir = out / "yolo", out / "ssd"
    yolo_dir.mkdir(parents=True, exist_ok=True)
    ssd_dir.mkdir(parents=True, exist_ok=True)
    images = get_images(args.input)
    if not images:
        raise SystemExit("No supported images found. Add JPG/PNG files or provide an image path.")

    print(f"Device: {device}. Loading pretrained models...")
    yolo = YOLO("yolov8n.pt")
    weights = SSD300_VGG16_Weights.DEFAULT
    ssd = ssd300_vgg16(weights=weights).to(device).eval()
    preprocess = weights.transforms()

    # Warm-up both models to reduce one-time initialization bias.
    warm = torch.zeros((3, 300, 300), dtype=torch.uint8)
    with torch.inference_mode():
        _ = ssd([preprocess(warm).to(device)])
        _ = yolo.predict(source=str(images[0]), device=device, verbose=False)

    rows = []
    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Skipping unreadable image: {img_path}")
            continue
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # YOLO inference
        if device == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        yres = yolo.predict(source=rgb, conf=args.conf, device=device, verbose=False)[0]
        if device == "cuda": torch.cuda.synchronize()
        yolo_ms = (time.perf_counter() - t0) * 1000
        yboxes, ylabels, yscores = [], [], []
        if yres.boxes is not None:
            for b in yres.boxes:
                yboxes.append(b.xyxy[0].cpu().numpy().tolist())
                ylabels.append(yolo.names[int(b.cls.item())])
                yscores.append(float(b.conf.item()))
        y_annotated = draw_boxes(image, yboxes, ylabels, yscores, (40, 220, 40))
        cv2.imwrite(str(yolo_dir / f"{img_path.stem}_yolo.jpg"), y_annotated)

        # SSD inference
        tensor = preprocess(torch.from_numpy(rgb).permute(2, 0, 1)).to(device)
        if device == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            pred = ssd([tensor])[0]
        if device == "cuda": torch.cuda.synchronize()
        ssd_ms = (time.perf_counter() - t0) * 1000
        sboxes, slabels, sscores = [], [], []
        categories = weights.meta["categories"]
        for box, label_id, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
            score = float(score.item())
            if score >= args.conf:
                sboxes.append(box.cpu().numpy().tolist())
                slabels.append(categories[int(label_id)])
                sscores.append(score)
        s_annotated = draw_boxes(image, sboxes, slabels, sscores, (0, 165, 255))
        cv2.imwrite(str(ssd_dir / f"{img_path.stem}_ssd.jpg"), s_annotated)

        rows.append({
            "image": img_path.name,
            "device": device,
            "yolo_inference_ms": round(yolo_ms, 3),
            "yolo_fps": round(1000 / yolo_ms, 2) if yolo_ms else 0,
            "yolo_detections": len(yboxes),
            "ssd_inference_ms": round(ssd_ms, 3),
            "ssd_fps": round(1000 / ssd_ms, 2) if ssd_ms else 0,
            "ssd_detections": len(sboxes),
            "confidence_threshold": args.conf
        })
        print(f"{img_path.name}: YOLO {yolo_ms:.1f} ms ({len(yboxes)} boxes) | SSD {ssd_ms:.1f} ms ({len(sboxes)} boxes)")

    if not rows:
        raise SystemExit("No readable images were processed.")
    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison.csv", index=False)
    summary = [
        f"Device: {device}",
        f"Images processed: {len(df)}",
        f"YOLO mean inference: {df.yolo_inference_ms.mean():.2f} ms | mean FPS: {df.yolo_fps.mean():.2f}",
        f"SSD mean inference: {df.ssd_inference_ms.mean():.2f} ms | mean FPS: {df.ssd_fps.mean():.2f}",
        f"YOLO mean detections/image: {df.yolo_detections.mean():.2f}",
        f"SSD mean detections/image: {df.ssd_detections.mean():.2f}",
        "Note: detections per image are not an accuracy metric; use ground-truth evaluation for AP/mAP."
    ]
    (out / "summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n" + "\n".join(summary))
    print(f"\nSaved results to: {out.resolve()}")

if __name__ == "__main__":
    main()
