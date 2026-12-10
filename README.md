# YOLOv8n vs SSD300 VGG16 — Object Detection Benchmark

A comparative study of two deep-learning object detection models using Python, PyTorch, Ultralytics YOLO and the COCO 2017 dataset.

**YOLOv8n | SSD300 VGG16 | Object Detection | Computer Vision | COCO Evaluation**

---

## Project Overview

This project implements and compares two single-stage object detection models:

- **YOLOv8n** — a lightweight object detector from Ultralytics.
- **SSD300 VGG16** — Single Shot MultiBox Detector with a VGG16 backbone, implemented using Torchvision.

Both models are used to detect objects in images. The project provides a common inference pipeline, annotated prediction images, performance measurements and COCO-based accuracy evaluation.

The comparison focuses on:

- Object detection performance
- Inference latency
- Frames per second (FPS)
- Average Precision (AP)
- Visual comparison of predicted bounding boxes

## Models Compared

| Feature | YOLOv8n | SSD300 VGG16 |
|---|---|---|
| Architecture | YOLO | SSD |
| Detector type | Single-stage | Single-stage |
| Framework | Ultralytics | PyTorch Torchvision |
| Pretrained dataset | COCO | COCO |
| Main purpose | Efficient detection | Multi-scale detection |

## Experimental Results

The project contains two separate experiments. Their results should be interpreted independently because they use different evaluation settings.

### 1. Inference Speed Comparison

**Experiment:** 56 images, CPU, confidence threshold 0.25.

| Metric | YOLOv8n | SSD300 VGG16 |
|---|---:|---:|
| Mean inference latency | 46.95 ms | 408.57 ms |
| Mean per-image FPS | 22.03 | 2.46 |
| Mean detections per image | 6.68 | 5.04 |

**Key observation:** YOLOv8n recorded approximately 8.70 times lower mean inference latency than SSD300 VGG16 in this experiment.

### 2. COCO 2017 Accuracy Evaluation

**Experiment:** Complete COCO 2017 validation set — 5,000 images, CPU, confidence threshold 0.001.

| Evaluation metric | YOLOv8n | SSD300 VGG16 |
|---|---:|---:|
| AP (IoU 0.50:0.95) | 36.3% | 25.1% |
| AP50 | 52.5% | 41.5% |
| AP75 | 38.7% | 26.2% |
| AP Small | 17.5% | 5.5% |
| AP Medium | 40.1% | 26.8% |
| AP Large | 51.5% | 43.5% |
| AR (maxDets=100) | 52.2% | 36.5% |

**Key observation:** YOLOv8n achieved higher AP and AR across all the reported metrics in this evaluation.

*Note: COCO AP is an object-detection evaluation metric, not ordinary classification accuracy. The speed and accuracy experiments use different image sets and confidence thresholds.*

## Project Structure

```text
yolo_ssd_comparison_project/
│
├── src/
│   ├── compare.py
│   ├── evaluate_coco.py
│   └── README_RESULTS.txt
│
├── sample_images/
│   ├── test_01.jpg
│   ├── test_02.jpg
│   └── ...
│
├── outputs/
│   ├── yolo/
│   ├── ssd/
│   ├── comparison.csv
│   └── summary.txt
│
├── docs/
│   ├── YOLO_SSD_Comparative_Study_Report.pdf
│   └── YOLO_SSD_PPT.pptx
│
├── README.md
├── REPORT.md
├── requirements.txt
└── .gitignore
```

The COCO dataset, downloaded model weights and large prediction JSON files are not included in this repository.

## Technologies Used

- Python 3.11
- PyTorch
- Torchvision
- Ultralytics YOLO
- OpenCV
- NumPy
- Pandas
- pycocotools
- Git and GitHub

## Installation and Setup

### Prerequisites

- Python 3.10 or 3.11
- Git
- 8 GB RAM recommended
- Internet connection for downloading pretrained model weights

### 1. Clone the repository

```bash
git clone https://github.com/vikassharma000110074-eng/yolo-ssd-object-detection.git
```

### 2. Open the project directory

```bash
cd yolo-ssd-object-detection
```

### 3. Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv venv
```

### 4. Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Object Detection Comparison

Place your JPG or PNG images inside `sample_images/`.

Run:

```bash
python src/compare.py --input sample_images --output outputs
```

The program executes both models and saves annotated images and comparison results.

### Generated outputs

- `outputs/yolo/` — YOLOv8n annotated predictions.
- `outputs/ssd/` — SSD300 annotated predictions.
- `outputs/comparison.csv` — per-image comparison metrics.
- `outputs/summary.txt` — summary of inference performance.

## Running COCO Evaluation

To reproduce the full validation evaluation, download the COCO 2017 validation images and annotations from the [official COCO dataset website](https://cocodataset.org/).

Organize the downloaded files as follows:

```text
coco/
├── val2017/
│   ├── 000000000139.jpg
│   └── ...
└── annotations/
    └── instances_val2017.json
```

Install the optional evaluation dependency if required:

```bash
pip install pycocotools
```

Run the evaluation:

```powershell
python src/evaluate_coco.py --images coco/val2017 --annotations coco/annotations/instances_val2017.json --limit 5000 --device cpu --conf 0.001
```

The evaluation generates COCO-style AP and AR metrics. The dataset is not included in this GitHub repository and must be downloaded separately.

## Visual Results

The repository contains annotated prediction images from both models.

Compare the corresponding files in:

- `outputs/yolo/`
- `outputs/ssd/`

These examples allow visual inspection of predicted object classes, bounding boxes and confidence scores.

## Key Findings

1. YOLOv8n recorded lower mean inference latency in the 56-image CPU experiment.
2. YOLOv8n achieved higher COCO AP and AR in the complete 5,000-image validation evaluation.
3. Both models are single-stage object detectors but use different prediction architectures.
4. Object detection performance should be evaluated using ground-truth annotations rather than detection counts alone.

## Limitations

- Inference speed depends on hardware, image resolution and software configuration.
- The speed experiment and COCO accuracy experiment use different evaluation settings.
- Pretrained models may not perform equally well on domain-specific objects.
- Results apply to the tested model variants and configurations, not every YOLO or SSD model.

## Future Improvements

- Compare additional YOLO model sizes.
- Evaluate on domain-specific datasets.
- Add video and webcam object detection.
- Implement object tracking.
- Explore model quantization and ONNX deployment.
- Build an interactive dashboard for comparing model performance.

## Project Documentation

The `docs/` directory contains the academic project deliverables:

- **[Project Report (PDF)](docs/YOLO_SSD_Comparative_Study_Report.pdf)**
- **[Project Presentation (PowerPoint)](docs/YOLO_SSD_PPT.pptx)**

## Authors

**Vikas Sharma** — MSc Data Science  
**Hari Kishan** — MSc Data Science  
**REVA University**

**Project Supervisor:** Prof. Prativa Mishra  
**Academic Year:** 2026–2027

---

## References

1. Redmon et al. (2016). *You Only Look Once: Unified, Real-Time Object Detection*. CVPR.
2. Liu et al. (2016). *SSD: Single Shot MultiBox Detector*. ECCV.
3. Lin et al. (2014). *Microsoft COCO: Common Objects in Context*. ECCV.
4. [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
5. [Torchvision SSD Documentation](https://pytorch.org/vision/stable/models/ssd.html)
6. [COCO Dataset](https://cocodataset.org/)

---

**If you find this project useful, consider giving the repository a star!**