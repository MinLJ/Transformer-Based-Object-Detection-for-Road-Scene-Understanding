# Transformer-Based Object Detection for Road Scene Understanding

This repository contains the code and selected experimental results for the MFE204TC CW2 case study: **Comparing YOLOv8n and Optimised RT-DETR-L for Road Scene Object Detection**.

## Project Aim

The project compares a lightweight YOLOv8n baseline with a Transformer-based RT-DETR-L detector on a small structured road-scene image subset. The study focuses on:

* detection quantity and confidence;
* inference speed;
* scenario-level performance;
* manual failure-case evaluation;
* targeted RT-DETR-L post-processing optimisation.

The main purpose is not to prove that RT-DETR-L is universally better than YOLOv8n. Instead, the project investigates whether a Transformer-based detector can provide more useful road-scene information in difficult visual conditions, and how its redundant outputs can be controlled through post-processing.

## Models

Two pretrained object detection models are used:

* **YOLOv8n** as the lightweight baseline;
* **RT-DETR-L** as the Transformer-based detector.

YOLOv8n is kept as a baseline with standard inference settings. RT-DETR-L is further optimised using:

* confidence threshold adjustment;
* maximum detection limitation;
* class-aware NMS;
* improved visualisation;
* failure-case-based evaluation.

## Dataset Structure

The selected image subset contains 20 road-scene images grouped into four scenarios:

```text
data/selected_images/
├── 01_Daytime_normal
├── 02_Night_lowlight
├── 03_Occlusion_crowded
└── 04_Small_distant
```

Each scenario contains five images.

The full image subset is not included in this repository to keep the repository lightweight. Before running the scripts, please place the selected road-scene images under `data/selected_images/` using the structure shown above.

## Environment

The experiments were conducted using:

* Python 3.10
* PyTorch with CUDA 12.8 support
* Ultralytics
* OpenCV
* Pandas
* Matplotlib
* Torchvision

For RTX 50-series GPUs, PyTorch was installed using the CUDA 12.8 nightly wheel:

```powershell
python -m pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```

Then install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Model Weights

Model weights are not included in this repository.

Please place the pretrained weights under:

```text
weights/
├── yolov8n.pt
└── rtdetr-l.pt
```

The weights can be downloaded automatically by Ultralytics when the models are first used, or copied manually into the `weights/` folder.

## Main Scripts

### 1. Batch Inference

```powershell
python src/batch_inference.py
```

This script runs YOLOv8n and RT-DETR-L on the selected road-scene images. It generates:

* visual detection outputs;
* post-processed label `.txt` files;
* batch inference summaries;
* model-level summaries;
* scenario-level summaries;
* class-level summaries;
* manual evaluation templates;
* scenario-level figures.

The script uses a `run_id` for each experiment, so different experiment runs will not overwrite previous results.

### 2. Manual Score Analysis

```powershell
python src/manual_score_analysis.py
```

This script analyses the filled manual evaluation CSV file and generates:

* manual score by model;
* manual score by scenario;
* manual score by image;
* failure type summary;
* failure severity figures;
* manual quality comparison figures.

### 3. Label TXT to Readable CSV

```powershell
python src/convert_labels_txt_to_csv.py
```

This script converts YOLO-style label `.txt` files into readable `.csv` files. Each image receives a corresponding CSV file containing class name, confidence and normalised bounding-box coordinates.

This is designed to help manual evaluators inspect model outputs more easily.

## Output Structure

A typical run creates folders such as:

```text
outputs/runs/<run_id>/
results/runs/<run_id>/
figures/runs/<run_id>/
```

The `results` folder contains CSV summaries, while the `figures` folder contains plots for report use.

Selected final results can be placed under:

```text
results/selected_final_results/
figures/selected_final_figures/
```

## Evaluation Method

The evaluation has two parts.

### Automatic Statistics

The batch inference script records:

* number of detections;
* road-relevant detection count;
* average confidence;
* maximum confidence;
* inference time;
* FPS;
* class-level distribution;
* scenario-level performance.

### Manual Failure-Case Evaluation

Because the selected image subset does not include full ground-truth bounding-box annotations, standard mAP evaluation is not calculated. Instead, this project uses a structured manual evaluation scheme to quantify:

* useful detection score;
* false positives;
* missed key road objects;
* wrong classifications;
* redundant boxes;
* visual clarity;
* key failure type.

This manual evaluation does not replace standard object detection metrics such as mAP. It is used as a practical supplementary method for comparing failure patterns in a coursework-scale case study.

## Key Findings

The experiments suggest that YOLOv8n produces cleaner and more readable outputs, with fewer false positives and redundant boxes. However, it tends to miss many key road objects, especially in small-object, distant-object and crowded scenarios.

RT-DETR-L provides more useful road-scene information and detects more key objects. However, it also produces more false positives, wrong classifications and redundant boxes.

Targeted RT-DETR-L post-processing improves output compactness and visual readability, but aggressive filtering may increase missed detections. Therefore, the project shows that Transformer-based detection can be more informative for complex road-scene understanding, but it requires careful post-processing to balance detection completeness and readability.

## Repository Structure

```text
src/
├── batch_inference.py
├── manual_score_analysis.py
└── convert_labels_txt_to_csv.py

data/
└── README.md

results/
└── selected_final_results/

figures/
└── selected_final_figures/

docs/
└── experiment_notes.md

README.md
requirements.txt
.gitignore
```

## Notes

Large files such as model weights, generated output images and full run folders are not tracked by Git. They are excluded using `.gitignore`.

The repository is intended to provide the code, selected results and analysis workflow for the CW2 case study, while keeping the project lightweight and reproducible.
```