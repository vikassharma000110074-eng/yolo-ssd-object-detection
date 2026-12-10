"""
Optional COCO-style evaluation.
This script runs inference on a common COCO image subset and computes AP using pycocotools.
It intentionally supports a --limit option; use the full validation set for official-style evaluation.
"""
import argparse, json, time
from pathlib import Path
import torch
from ultralytics import YOLO
from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights
from torchvision.transforms.functional import to_tensor
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--device", default="auto", choices=["auto","cpu","cuda"])
    p.add_argument("--conf", type=float, default=0.001, help="Low threshold recommended for AP evaluation")
    args = p.parse_args()
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    if device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")

    coco = COCO(args.annotations)
    ids = sorted(coco.getImgIds())[:args.limit]
    id_to_file = {x["id"]: x["file_name"] for x in coco.loadImgs(ids)}
    yolo = YOLO("yolov8n.pt")
    w = SSD300_VGG16_Weights.DEFAULT
    ssd = ssd300_vgg16(weights=w).to(device).eval()
    transform = w.transforms()
    # Map COCO category IDs to contiguous model category indices by category name.
    cats = coco.loadCats(coco.getCatIds())
    name_to_coco = {c["name"]: c["id"] for c in cats}
    ssd_categories = w.meta["categories"]
    results = {"yolo": [], "ssd": []}

    for n, image_id in enumerate(ids, 1):
        path = Path(args.images) / id_to_file[image_id]
        if not path.exists(): continue
        image = Image.open(path).convert("RGB")
        width, height = image.size

        yr = yolo.predict(source=str(path), conf=args.conf, device=device, verbose=False)[0]
        if yr.boxes is not None:
            for b in yr.boxes:
                cls_name = yolo.names[int(b.cls.item())]
                cat_id = name_to_coco.get(cls_name)
                if cat_id is None: continue
                x1,y1,x2,y2 = map(float, b.xyxy[0].cpu().tolist())
                results["yolo"].append({"image_id": image_id, "category_id": cat_id,
                    "bbox":[x1,y1,x2-x1,y2-y1], "score":float(b.conf.item())})

        tensor = transform(to_tensor(image)).to(device)
        with torch.inference_mode(): pred = ssd([tensor])[0]
        for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
            score = float(score.item())
            if score < args.conf: continue
            name = ssd_categories[int(label)]
            cat_id = name_to_coco.get(name)
            if cat_id is None: continue
            x1,y1,x2,y2 = map(float, box.cpu().tolist())
            results["ssd"].append({"image_id": image_id, "category_id": cat_id,
                "bbox":[x1,y1,x2-x1,y2-y1], "score":score})
        if n % 50 == 0: print(f"Processed {n}/{len(ids)}")

    for model, detections in results.items():
        out_file = Path(f"{model}_coco_predictions.json")
        out_file.write_text(json.dumps(detections), encoding="utf-8")
        if not detections:
            print(f"{model}: no detections; skipping COCOeval")
            continue
        dt = coco.loadRes(str(out_file))
        ev = COCOeval(coco, dt, "bbox")
        ev.params.imgIds = ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
        print(f"{model} evaluated on {len(ids)} selected image IDs. Prediction file: {out_file}")

if __name__ == "__main__":
    main()
