from pathlib import Path
from datetime import datetime
import json
import time
import hashlib

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torchvision.ops import nms

from ultralytics import YOLO, RTDETR


# ============================================================
# Project configuration
# ============================================================

PROJECT_ROOT = Path(r"D:\MFE204\CW2")

INPUT_DIR = PROJECT_ROOT / "data" / "selected_images"

WEIGHTS_DIR = PROJECT_ROOT / "weights"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "runs"
RESULTS_ROOT = PROJECT_ROOT / "results" / "runs"
FIGURES_ROOT = PROJECT_ROOT / "figures" / "runs"

for folder in [OUTPUT_ROOT, RESULTS_ROOT, FIGURES_ROOT]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# Experiment configuration
# ============================================================

DEVICE = 0
IMAGE_SIZE = 640
WARMUP_RUNS = 1
USE_HALF_PRECISION = True

FILTER_TO_ROAD_CLASSES = False

ROAD_RELEVANT_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign",
    "parking meter",
    "bench"
}

# This run name should clearly describe the experiment.
RUN_NOTE = "rtdetr_custom_nms_conf035_max40_visual_label_fix"

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{RUN_NOTE}"

OUTPUT_DIR = OUTPUT_ROOT / RUN_ID
RESULTS_DIR = RESULTS_ROOT / RUN_ID
FIGURES_DIR = FIGURES_ROOT / RUN_ID

for folder in [OUTPUT_DIR, RESULTS_DIR, FIGURES_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# Model configuration
# ============================================================

MODELS = {
    "YOLOv8n": {
        "type": "yolo",
        "weights": WEIGHTS_DIR / "yolov8n.pt",
        "output_name": "yolov8n",

        # Baseline setting
        "conf": 0.25,
        "iou": 0.50,
        "max_det": 100,

        # Keep YOLO as baseline. Do not apply extra custom NMS.
        "custom_nms": False,
        "custom_nms_iou": 0.50,
        "top_k_after_nms": 100
    },

    "RT-DETR-L": {
        "type": "rtdetr",
        "weights": WEIGHTS_DIR / "rtdetr-l.pt",
        "output_name": "rtdetr_l_custom_nms",

        # Targeted RT-DETR optimisation.
        # You can later compare conf=0.30, 0.35 and 0.40.
        "conf": 0.35,
        "iou": 0.50,
        "max_det": 80,

        # Additional class-aware NMS after model prediction.
        # This reduces duplicated / overlapping boxes.
        "custom_nms": True,
        "custom_nms_iou": 0.45,

        # Keep only top-k boxes after NMS to reduce visual clutter.
        "top_k_after_nms": 40
    }
}


# ============================================================
# File utilities
# ============================================================

def get_image_files(input_dir: Path):
    """
    Recursively collect supported image files.
    This avoids duplicate matches on Windows caused by case-insensitive suffixes.
    """
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    image_files = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in supported_exts
    ]

    return sorted(image_files)


def load_model(model_name: str, model_info: dict):
    """
    Load YOLO or RT-DETR model.
    """
    weight_path = model_info["weights"]

    if not weight_path.exists():
        raise FileNotFoundError(f"Model weight not found: {weight_path}")

    print(f"Loading {model_name} from: {weight_path}")

    if model_info["type"] == "yolo":
        return YOLO(str(weight_path))

    if model_info["type"] == "rtdetr":
        return RTDETR(str(weight_path))

    raise ValueError(f"Unsupported model type: {model_info['type']}")


def warmup_model(model, model_info: dict, image_files):
    """
    Warm-up inference avoids counting first-run CUDA/model-loading overhead.
    """
    if WARMUP_RUNS <= 0 or not image_files:
        return

    warmup_image = image_files[0]
    print(f"Warm-up image: {warmup_image.relative_to(INPUT_DIR).as_posix()}")

    for i in range(WARMUP_RUNS):
        print(f"Warm-up run {i + 1}/{WARMUP_RUNS}")

        _ = model.predict(
            source=str(warmup_image),
            save=False,
            conf=model_info["conf"],
            iou=model_info["iou"],
            imgsz=IMAGE_SIZE,
            max_det=model_info["max_det"],
            device=DEVICE,
            half=USE_HALF_PRECISION,
            verbose=False
        )


# ============================================================
# Detection extraction and post-processing
# ============================================================

def extract_detections_from_result(result):
    """
    Convert one Ultralytics result into a list of detection dictionaries.

    Each detection:
    {
        class_id,
        class_name,
        confidence,
        xyxy: [x1, y1, x2, y2]
    }
    """
    detections = []

    if result.boxes is None or len(result.boxes) == 0:
        return detections

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()

    for box, cls_id, conf in zip(boxes_xyxy, class_ids, confidences):
        class_name = result.names[int(cls_id)]

        detections.append({
            "class_id": int(cls_id),
            "class_name": class_name,
            "confidence": float(conf),
            "xyxy": [float(v) for v in box]
        })

    return detections


def apply_class_aware_nms(detections, iou_threshold=0.45, top_k=40):
    """
    Apply class-aware NMS to reduce duplicated boxes.
    NMS is applied separately for each class, so different classes are not suppressed.
    """
    if not detections:
        return []

    final_detections = []

    class_ids = sorted(set(det["class_id"] for det in detections))

    for cls_id in class_ids:
        cls_dets = [det for det in detections if det["class_id"] == cls_id]

        boxes = torch.tensor([det["xyxy"] for det in cls_dets], dtype=torch.float32)
        scores = torch.tensor([det["confidence"] for det in cls_dets], dtype=torch.float32)

        keep_indices = nms(boxes, scores, iou_threshold)

        for idx in keep_indices.tolist():
            final_detections.append(cls_dets[idx])

    # Sort by confidence descending and keep top-k
    final_detections = sorted(
        final_detections,
        key=lambda x: x["confidence"],
        reverse=True
    )

    return final_detections[:top_k]


def postprocess_detections(detections, model_info: dict):
    """
    Apply optional custom NMS and top-k filtering.
    """
    if not detections:
        return []

    if model_info.get("custom_nms", False):
        detections = apply_class_aware_nms(
            detections=detections,
            iou_threshold=model_info["custom_nms_iou"],
            top_k=model_info["top_k_after_nms"]
        )
    else:
        detections = sorted(
            detections,
            key=lambda x: x["confidence"],
            reverse=True
        )[:model_info["top_k_after_nms"]]

    return detections


def summarise_detections(detections):
    """
    Generate summary values from final detections.
    """
    if not detections:
        return {
            "num_detections_all": 0,
            "num_detections_road": 0,
            "avg_confidence_all": 0.0,
            "avg_confidence_road": 0.0,
            "max_confidence": 0.0,
            "detected_classes_all": "",
            "detected_classes_road": "",
            "class_count_summary_all": "",
            "class_count_summary_road": "",
        }

    all_items = [(det["class_name"], det["confidence"]) for det in detections]
    road_items = [
        (det["class_name"], det["confidence"])
        for det in detections
        if det["class_name"] in ROAD_RELEVANT_CLASSES
    ]

    def summarise_items(items):
        if not items:
            return {
                "num": 0,
                "avg_conf": 0.0,
                "detected_classes": "",
                "class_count_summary": ""
            }

        names = [item[0] for item in items]
        confs = [item[1] for item in items]

        class_counts = {}
        for name in names:
            class_counts[name] = class_counts.get(name, 0) + 1

        class_count_summary = "; ".join(
            [f"{cls}:{count}" for cls, count in sorted(class_counts.items())]
        )

        return {
            "num": len(items),
            "avg_conf": round(sum(confs) / len(confs), 4),
            "detected_classes": "; ".join(names),
            "class_count_summary": class_count_summary
        }

    all_summary = summarise_items(all_items)
    road_summary = summarise_items(road_items)

    return {
        "num_detections_all": all_summary["num"],
        "num_detections_road": road_summary["num"],
        "avg_confidence_all": all_summary["avg_conf"],
        "avg_confidence_road": road_summary["avg_conf"],
        "max_confidence": round(max(det["confidence"] for det in detections), 4),
        "detected_classes_all": all_summary["detected_classes"],
        "detected_classes_road": road_summary["detected_classes"],
        "class_count_summary_all": all_summary["class_count_summary"],
        "class_count_summary_road": road_summary["class_count_summary"],
    }


# ============================================================
# Custom visualisation
# ============================================================

def stable_color_from_class(class_name):
    """
    Generate a stable BGR color from class name.
    """
    digest = hashlib.md5(class_name.encode("utf-8")).hexdigest()
    r = int(digest[0:2], 16)
    g = int(digest[2:4], 16)
    b = int(digest[4:6], 16)

    # Avoid too dark colors.
    r = max(r, 80)
    g = max(g, 80)
    b = max(b, 80)

    return (b, g, r)


def rectangles_overlap(rect1, rect2):
    """
    rect = (x1, y1, x2, y2)
    """
    x11, y11, x12, y12 = rect1
    x21, y21, x22, y22 = rect2

    if x12 < x21 or x22 < x11:
        return False
    if y12 < y21 or y22 < y11:
        return False
    return True


def find_label_position(image_shape, box, text_size, occupied_rects):
    """
    Find a readable label position around the detection box.
    Try multiple positions to avoid overlapping previous labels.
    """
    h_img, w_img = image_shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    text_w, text_h = text_size

    pad = 3
    label_w = text_w + 2 * pad
    label_h = text_h + 2 * pad

    candidate_positions = []

    # Above box
    for offset in range(0, 80, 16):
        candidate_positions.append((x1, y1 - label_h - 2 - offset))

    # Below box
    for offset in range(0, 80, 16):
        candidate_positions.append((x1, y2 + 2 + offset))

    # Right side
    for offset in range(0, 80, 16):
        candidate_positions.append((x2 + 2, y1 + offset))

    # Left side
    for offset in range(0, 80, 16):
        candidate_positions.append((x1 - label_w - 2, y1 + offset))

    # Try to find non-overlapping position inside image
    for lx, ly in candidate_positions:
        lx = max(0, min(lx, w_img - label_w - 1))
        ly = max(0, min(ly, h_img - label_h - 1))

        rect = (lx, ly, lx + label_w, ly + label_h)

        if all(not rectangles_overlap(rect, existing) for existing in occupied_rects):
            return lx, ly, rect

    # If no good position, place above box with clipping.
    lx = max(0, min(x1, w_img - label_w - 1))
    ly = max(0, min(y1 - label_h - 2, h_img - label_h - 1))
    rect = (lx, ly, lx + label_w, ly + label_h)
    return lx, ly, rect


def draw_transparent_label(image, text, label_rect, text_origin, color, alpha=0.35):
    """
    Draw semi-transparent label background and text.
    """
    x1, y1, x2, y2 = label_rect

    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=-1)

    image[y1:y2, x1:x2] = cv2.addWeighted(
        overlay[y1:y2, x1:x2],
        alpha,
        image[y1:y2, x1:x2],
        1 - alpha,
        0
    )

    cv2.putText(
        image,
        text,
        text_origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )


def draw_custom_predictions(image_path: Path, detections, output_path: Path):
    """
    Draw boxes and labels manually.

    Visual improvements:
    - semi-transparent labels
    - automatic label offset
    - smaller text for small targets
    - low confidence drawn first, high confidence drawn last
    """
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Draw lower-confidence boxes first, high-confidence boxes later.
    detections_to_draw = sorted(detections, key=lambda x: x["confidence"])

    occupied_label_rects = []

    for det in detections_to_draw:
        x1, y1, x2, y2 = [int(v) for v in det["xyxy"]]
        class_name = det["class_name"]
        conf = det["confidence"]

        color = stable_color_from_class(class_name)

        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)
        min_side = min(box_w, box_h)

        # Smaller text and thinner boxes for small objects.
        if min_side < 30:
            font_scale = 0.32
            thickness = 1
        elif min_side < 60:
            font_scale = 0.38
            thickness = 1
        else:
            font_scale = 0.45
            thickness = 2

        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        label = f"{class_name} {conf:.2f}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            1
        )

        label_x, label_y, label_rect = find_label_position(
            image_shape=image.shape,
            box=[x1, y1, x2, y2],
            text_size=(text_w, text_h + baseline),
            occupied_rects=occupied_label_rects
        )

        # Semi-transparent label background
        x_min, y_min, x_max, y_max = label_rect
        overlay = image.copy()
        cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), color, thickness=-1)
        alpha = 0.35
        image[y_min:y_max, x_min:x_max] = cv2.addWeighted(
            overlay[y_min:y_max, x_min:x_max],
            alpha,
            image[y_min:y_max, x_min:x_max],
            1 - alpha,
            0
        )

        cv2.putText(
            image,
            label,
            (label_x + 3, label_y + text_h + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        occupied_label_rects.append(label_rect)

    cv2.imwrite(str(output_path), image)


def save_final_labels_txt(image_path: Path, detections, label_txt_path: Path):
    """
    Save final post-processed labels in YOLO-style txt format:
    class_id x_center y_center width height confidence

    Coordinates are normalised to [0, 1].
    """
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    h_img, w_img = image.shape[:2]

    label_txt_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []

    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]

        x_center = ((x1 + x2) / 2) / w_img
        y_center = ((y1 + y2) / 2) / h_img
        width = (x2 - x1) / w_img
        height = (y2 - y1) / h_img

        line = (
            f"{det['class_id']} "
            f"{x_center:.6f} {y_center:.6f} "
            f"{width:.6f} {height:.6f} "
            f"{det['confidence']:.6f}"
        )

        lines.append(line)

    with open(label_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# Inference
# ============================================================

def run_model_on_images(model_name: str, model_info: dict, image_files):
    print("\n" + "=" * 80)
    print(f"Running model: {model_name}")
    print("=" * 80)

    model = load_model(model_name, model_info)
    warmup_model(model, model_info, image_files)

    records = []
    class_records = []
    manual_eval_records = []

    for idx, img_path in enumerate(image_files, start=1):
        scenario = img_path.parent.name
        relative_path = img_path.relative_to(INPUT_DIR).as_posix()

        print(f"[{idx}/{len(image_files)}] {relative_path}")

        model_output_dir = OUTPUT_DIR / model_info["output_name"] / scenario
        visual_dir = model_output_dir / "pred"
        labels_dir = model_output_dir / "labels_final"

        visual_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        start_time = time.perf_counter()

        try:
            results = model.predict(
                source=str(img_path),
                save=False,
                conf=model_info["conf"],
                iou=model_info["iou"],
                imgsz=IMAGE_SIZE,
                max_det=model_info["max_det"],
                device=DEVICE,
                half=USE_HALF_PRECISION,
                verbose=False
            )
        except RuntimeError as e:
            if "half" in str(e).lower():
                print("Half precision failed. Set USE_HALF_PRECISION = False and run again.")
            raise e

        end_time = time.perf_counter()

        inference_time = end_time - start_time
        fps = 1.0 / inference_time if inference_time > 0 else 0.0

        result = results[0]

        raw_detections = extract_detections_from_result(result)
        final_detections = postprocess_detections(raw_detections, model_info)

        # Save custom visualisation
        output_image_path = visual_dir / img_path.name
        draw_custom_predictions(
            image_path=img_path,
            detections=final_detections,
            output_path=output_image_path
        )

        # Save final labels txt
        label_txt_path = labels_dir / f"{img_path.stem}.txt"
        save_final_labels_txt(
            image_path=img_path,
            detections=final_detections,
            label_txt_path=label_txt_path
        )

        summary = summarise_detections(final_detections)

        if FILTER_TO_ROAD_CLASSES:
            num_detections_reported = summary["num_detections_road"]
            avg_confidence_reported = summary["avg_confidence_road"]
            detected_classes_reported = summary["detected_classes_road"]
            class_count_summary_reported = summary["class_count_summary_road"]
        else:
            num_detections_reported = summary["num_detections_all"]
            avg_confidence_reported = summary["avg_confidence_all"]
            detected_classes_reported = summary["detected_classes_all"]
            class_count_summary_reported = summary["class_count_summary_all"]

        records.append({
            "run_id": RUN_ID,
            "model": model_name,
            "image": relative_path,
            "image_name": img_path.name,
            "scenario": scenario,

            "num_detections_reported": num_detections_reported,
            "avg_confidence_reported": avg_confidence_reported,
            "detected_classes_reported": detected_classes_reported,
            "class_count_summary_reported": class_count_summary_reported,

            "num_detections_all": summary["num_detections_all"],
            "num_detections_road": summary["num_detections_road"],
            "avg_confidence_all": summary["avg_confidence_all"],
            "avg_confidence_road": summary["avg_confidence_road"],
            "max_confidence": summary["max_confidence"],

            "detected_classes_all": summary["detected_classes_all"],
            "detected_classes_road": summary["detected_classes_road"],
            "class_count_summary_all": summary["class_count_summary_all"],
            "class_count_summary_road": summary["class_count_summary_road"],

            "inference_time_sec": round(inference_time, 4),
            "fps": round(fps, 2),

            "confidence_threshold": model_info["conf"],
            "iou_threshold_model": model_info["iou"],
            "custom_nms_used": model_info["custom_nms"],
            "custom_nms_iou": model_info["custom_nms_iou"],
            "max_det_model": model_info["max_det"],
            "top_k_after_nms": model_info["top_k_after_nms"],
            "image_size": IMAGE_SIZE,
            "half_precision": USE_HALF_PRECISION,
            "road_class_filter_used": FILTER_TO_ROAD_CLASSES,
            "visual_output_path": str(output_image_path),
            "label_txt_path": str(label_txt_path)
        })

        for det in final_detections:
            class_records.append({
                "run_id": RUN_ID,
                "model": model_name,
                "scenario": scenario,
                "image": relative_path,
                "class": det["class_name"],
                "confidence": round(float(det["confidence"]), 4),
                "is_road_relevant": det["class_name"] in ROAD_RELEVANT_CLASSES
            })

        manual_eval_records.append({
            "run_id": RUN_ID,
            "image": relative_path,
            "scenario": scenario,
            "model": model_name,
            "useful_detection_score_1_to_5": "",
            "false_positive_count": "",
            "missed_key_object_count": "",
            "wrong_class_count": "",
            "redundant_box_level_1_to_5": "",
            "visual_clarity_score_1_to_5": "",
            "key_failure_type": "",
            "main_false_positives": "",
            "main_missed_objects": "",
            "comment": "",
            "visual_output_path": str(output_image_path)
        })

    df_model = pd.DataFrame(records)
    model_csv_path = RESULTS_DIR / f"{model_info['output_name']}_summary.csv"
    df_model.to_csv(model_csv_path, index=False, encoding="utf-8-sig")

    print(f"Saved model raw results: {model_csv_path}")

    return records, class_records, manual_eval_records


# ============================================================
# Summary generation
# ============================================================

def generate_summaries(all_records, all_class_records, all_manual_eval_records):
    df = pd.DataFrame(all_records)

    batch_csv_path = RESULTS_DIR / "batch_inference_summary.csv"
    df.to_csv(batch_csv_path, index=False, encoding="utf-8-sig")

    model_summary = (
        df.groupby("model")
        .agg(
            num_images=("image", "nunique"),
            num_records=("image", "count"),
            avg_num_detections_reported=("num_detections_reported", "mean"),
            avg_num_detections_all=("num_detections_all", "mean"),
            avg_num_detections_road=("num_detections_road", "mean"),
            avg_confidence_reported=("avg_confidence_reported", "mean"),
            avg_confidence_all=("avg_confidence_all", "mean"),
            avg_confidence_road=("avg_confidence_road", "mean"),
            avg_inference_time_sec=("inference_time_sec", "mean"),
            avg_fps=("fps", "mean")
        )
        .reset_index()
    )

    numeric_cols = model_summary.select_dtypes(include=["number"]).columns
    model_summary[numeric_cols] = model_summary[numeric_cols].round(4)

    model_summary_path = RESULTS_DIR / "model_level_summary.csv"
    model_summary.to_csv(model_summary_path, index=False, encoding="utf-8-sig")

    scenario_summary = (
        df.groupby(["model", "scenario"])
        .agg(
            num_images=("image", "nunique"),
            num_records=("image", "count"),
            avg_num_detections_reported=("num_detections_reported", "mean"),
            avg_num_detections_all=("num_detections_all", "mean"),
            avg_num_detections_road=("num_detections_road", "mean"),
            avg_confidence_reported=("avg_confidence_reported", "mean"),
            avg_confidence_all=("avg_confidence_all", "mean"),
            avg_confidence_road=("avg_confidence_road", "mean"),
            avg_inference_time_sec=("inference_time_sec", "mean"),
            avg_fps=("fps", "mean")
        )
        .reset_index()
    )

    numeric_cols = scenario_summary.select_dtypes(include=["number"]).columns
    scenario_summary[numeric_cols] = scenario_summary[numeric_cols].round(4)

    scenario_summary_path = RESULTS_DIR / "scenario_level_summary.csv"
    scenario_summary.to_csv(scenario_summary_path, index=False, encoding="utf-8-sig")

    class_df = pd.DataFrame(all_class_records)
    class_raw_path = RESULTS_DIR / "class_level_raw.csv"
    class_summary_path = RESULTS_DIR / "class_level_summary.csv"

    if not class_df.empty:
        class_df.to_csv(class_raw_path, index=False, encoding="utf-8-sig")

        class_summary = (
            class_df.groupby(["model", "scenario", "class", "is_road_relevant"])
            .agg(
                count=("class", "count"),
                avg_confidence=("confidence", "mean")
            )
            .reset_index()
        )

        class_summary["avg_confidence"] = class_summary["avg_confidence"].round(4)
        class_summary.to_csv(class_summary_path, index=False, encoding="utf-8-sig")
    else:
        class_summary = pd.DataFrame()
        class_summary.to_csv(class_raw_path, index=False, encoding="utf-8-sig")
        class_summary.to_csv(class_summary_path, index=False, encoding="utf-8-sig")

    manual_eval_df = pd.DataFrame(all_manual_eval_records)
    manual_eval_path = RESULTS_DIR / "manual_evaluation_template.csv"
    manual_eval_df.to_csv(manual_eval_path, index=False, encoding="utf-8-sig")

    print("\nSaved result files:")
    print(f"- {batch_csv_path}")
    print(f"- {model_summary_path}")
    print(f"- {scenario_summary_path}")
    print(f"- {class_raw_path}")
    print(f"- {class_summary_path}")
    print(f"- {manual_eval_path}")

    print("\nModel-level summary:")
    print(model_summary)

    return model_summary, scenario_summary, class_summary


# ============================================================
# Figure generation
# ============================================================

def plot_grouped_bar(df, value_col, ylabel, title, filename):
    pivot_df = df.pivot(index="scenario", columns="model", values=value_col)

    ax = pivot_df.plot(kind="bar", figsize=(10, 5))

    ax.set_title(title)
    ax.set_xlabel("Scenario")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title="Model")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    output_path = FIGURES_DIR / filename
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved figure: {output_path}")


def generate_figures(scenario_summary):
    if scenario_summary.empty:
        print("No scenario summary available. Figures skipped.")
        return

    plot_grouped_bar(
        df=scenario_summary,
        value_col="avg_num_detections_reported",
        ylabel="Average Number of Detections",
        title="Average Detections by Scenario",
        filename="avg_detections_by_scenario.png"
    )

    plot_grouped_bar(
        df=scenario_summary,
        value_col="avg_num_detections_road",
        ylabel="Average Number of Road-Relevant Detections",
        title="Average Road-Relevant Detections by Scenario",
        filename="avg_road_relevant_detections_by_scenario.png"
    )

    plot_grouped_bar(
        df=scenario_summary,
        value_col="avg_confidence_reported",
        ylabel="Average Confidence",
        title="Average Confidence by Scenario",
        filename="avg_confidence_by_scenario.png"
    )

    plot_grouped_bar(
        df=scenario_summary,
        value_col="avg_fps",
        ylabel="Average FPS",
        title="Average FPS by Scenario",
        filename="avg_fps_by_scenario.png"
    )


# ============================================================
# Experiment config
# ============================================================

def save_experiment_config(image_files):
    config = {
        "run_id": RUN_ID,
        "run_note": RUN_NOTE,
        "project_root": str(PROJECT_ROOT),
        "input_dir": str(INPUT_DIR),
        "num_images": len(image_files),
        "image_size": IMAGE_SIZE,
        "device": f"cuda:{DEVICE}",
        "use_half_precision": USE_HALF_PRECISION,
        "filter_to_road_classes": FILTER_TO_ROAD_CLASSES,
        "warmup_runs": WARMUP_RUNS,
        "road_relevant_classes": sorted(list(ROAD_RELEVANT_CLASSES)),
        "models": {
            model_name: {
                "type": info["type"],
                "weights": str(info["weights"]),
                "conf": info["conf"],
                "iou": info["iou"],
                "max_det": info["max_det"],
                "custom_nms": info["custom_nms"],
                "custom_nms_iou": info["custom_nms_iou"],
                "top_k_after_nms": info["top_k_after_nms"],
                "output_name": info["output_name"]
            }
            for model_name, info in MODELS.items()
        },
        "visualisation": {
            "custom_visualisation": True,
            "semi_transparent_label": True,
            "automatic_label_offset": True,
            "small_object_font_scaling": True,
            "draw_order": "low_confidence_first_high_confidence_last"
        },
        "images": [
            img.relative_to(INPUT_DIR).as_posix()
            for img in image_files
        ]
    }

    config_path = RESULTS_DIR / "experiment_config.json"

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print(f"Saved experiment config: {config_path}")


# ============================================================
# Main
# ============================================================

def main():
    print("MFE204TC CW2 - RT-DETR Custom NMS and Improved Visualisation")
    print("=" * 80)
    print(f"Run ID: {RUN_ID}")

    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")

    image_files = get_image_files(INPUT_DIR)

    if not image_files:
        raise FileNotFoundError(f"No image files found in: {INPUT_DIR}")

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Input directory: {INPUT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Figures directory: {FIGURES_DIR}")

    print(f"Image size: {IMAGE_SIZE}")
    print(f"Device: cuda:{DEVICE}")
    print(f"Half precision: {USE_HALF_PRECISION}")
    print(f"Filter to road classes: {FILTER_TO_ROAD_CLASSES}")

    print("\nImages found:")
    for img in image_files:
        print(img.relative_to(INPUT_DIR).as_posix())

    print(f"\nTotal unique image files found: {len(image_files)}")

    save_experiment_config(image_files)

    all_records = []
    all_class_records = []
    all_manual_eval_records = []

    for model_name, model_info in MODELS.items():
        records, class_records, manual_eval_records = run_model_on_images(
            model_name=model_name,
            model_info=model_info,
            image_files=image_files
        )

        all_records.extend(records)
        all_class_records.extend(class_records)
        all_manual_eval_records.extend(manual_eval_records)

    model_summary, scenario_summary, class_summary = generate_summaries(
        all_records=all_records,
        all_class_records=all_class_records,
        all_manual_eval_records=all_manual_eval_records
    )

    generate_figures(scenario_summary)

    print("\nBatch inference completed successfully.")
    print(f"Run ID: {RUN_ID}")
    print(f"Results saved in: {RESULTS_DIR}")
    print(f"Figures saved in: {FIGURES_DIR}")
    print(f"Outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()