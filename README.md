# Comparative Study of Deep Learning Object Detection Models: YOLO vs SSD

**Submitted by:** Vikas Sharma (SRN: R25DG030) and Hari Kishan (SRN: R25DG035)  
**Submitted to:** Prof. Prativa Mishra  
**University:** REVA University

## 1. Project overview
This project compares two pretrained, single-stage object detectors:
- **YOLOv8n** (Ultralytics) — a compact YOLO-family detector.
- **SSD300 with VGG16 backbone** (Torchvision) — Single Shot MultiBox Detector.

The application runs both models on the same images, records inference time and detected objects, saves annotated images, and exports a CSV comparison. An optional COCO-format evaluation script computes mAP when ground-truth annotations are supplied.

> Important: inference confidence and speed from a few personal images are not substitutes for a controlled accuracy benchmark. Use the same hardware, image set, input conditions and evaluation protocol for a fair comparison.

## 2. Requirements
- Python 3.10 or 3.11 recommended
- 8 GB RAM recommended
- Internet connection on first run (downloads pretrained model weights)
- CPU works; an NVIDIA GPU with compatible PyTorch CUDA is faster

## 3. Setup (Windows PowerShell)
```powershell
cd yolo_ssd_comparison_project
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Run the comparison
Place JPG/PNG images in `sample_images/`, then run:
```powershell
python src/compare.py --input sample_images --output outputs
```
Or run one image:
```powershell
python src/compare.py --input path\to\image.jpg --output outputs
```

The first run downloads the pretrained weights. Results:
- `outputs/comparison.csv` — per-model timing and detections
- `outputs/yolo/` — YOLO annotated images
- `outputs/ssd/` — SSD annotated images
- `outputs/summary.txt` — average inference time and FPS

## 5. Optional COCO evaluation
For a proper mAP comparison, download COCO 2017 validation images and annotations from the official COCO dataset website. Keep the images in a folder and the annotation file at `annotations/instances_val2017.json`.
```powershell
python src/evaluate_coco.py --images path\to\val2017 --annotations path\to\instances_val2017.json --limit 500
```
The evaluator uses COCO ground-truth labels and reports COCO-style AP when the optional dependency is installed. A 500-image run is a subset experiment, not the official full validation score. Use the same image subset for both models.

## 6. Models and fairness notes
- YOLOv8n uses Ultralytics COCO-pretrained weights.
- SSD300 VGG16 uses Torchvision COCO V1 weights.
- The class vocabularies overlap through COCO's 80 object categories, but model output labels are mapped separately.
- Timings include model inference only after warm-up; preprocessing/postprocessing is not included in the reported model inference time.
- CPU/GPU, software versions, batch size and image resolution affect results. Record these in your final submission.

## 7. Troubleshooting
- **Slow first run:** pretrained weights are being downloaded.
- **Torch install issue:** install the PyTorch build matching your OS/CUDA from the official PyTorch installation selector, then install the remaining requirements.
- **No images found:** ensure `sample_images/` contains `.jpg`, `.jpeg` or `.png` files.
- **Out of memory:** use fewer images or run on CPU.


## Submission readiness

The project code is prepared, but actual experimental measurements have not yet been generated. Run the project and insert your real results into the report before submission. Accuracy or FPS values must not be invented.

Recommendation: Run the project on at least 20–50 images, generate the comparison CSV, and include the actual results and screenshots in the final submission. This will make the project stronger during faculty evaluation.
