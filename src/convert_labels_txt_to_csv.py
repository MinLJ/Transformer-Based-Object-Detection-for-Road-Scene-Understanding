from pathlib import Path
import pandas as pd


# ============================================================
# Project configuration
# ============================================================

PROJECT_ROOT = Path(r"D:\MFE204\CW2")

# 指定你要转换的 run_id。
# 这里填你当前这次实验的 run_id。
RUN_ID = "20260604_172642_rtdetr_custom_nms_conf035_max40_visual_label_fix"

# 如果不确定 run_id，可以去这个文件夹下面看：
# D:\MFE204\CW2\outputs\runs
OUTPUT_RUN_DIR = PROJECT_ROOT / "outputs" / "runs" / RUN_ID


# ============================================================
# COCO class names
# YOLOv8n and RT-DETR-L pretrained weights normally use COCO classes.
# ============================================================

COCO_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}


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
    "bench",
}


def parse_label_txt(txt_path: Path, model_name: str, scenario: str):
    """
    Parse one YOLO-style label txt file.

    Expected format:
    class_id x_center y_center width height confidence

    Example:
    0 0.474854 0.760742 0.131836 0.464844 0.942871
    """
    records = []

    if txt_path.stat().st_size == 0:
        return records

    with open(txt_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line_index, line in enumerate(lines, start=1):
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) < 6:
            print(f"Warning: skipped malformed line in {txt_path}: {line}")
            continue

        try:
            class_id = int(float(parts[0]))
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            confidence = float(parts[5])
        except ValueError:
            print(f"Warning: skipped invalid line in {txt_path}: {line}")
            continue

        class_name = COCO_NAMES.get(class_id, f"unknown_class_{class_id}")

        records.append({
            "image_name": txt_path.stem,
            "model": model_name,
            "scenario": scenario,
            "line_index": line_index,
            "class_id": class_id,
            "class_name": class_name,
            "is_road_relevant": class_name in ROAD_RELEVANT_CLASSES,
            "confidence": round(confidence, 6),
            "x_center_norm": round(x_center, 6),
            "y_center_norm": round(y_center, 6),
            "width_norm": round(width, 6),
            "height_norm": round(height, 6),
        })

    # 按置信度从高到低排序，方便标注同学优先看主要目标
    records = sorted(records, key=lambda x: x["confidence"], reverse=True)

    return records


def convert_all_label_txt_to_csv(output_run_dir: Path):
    """
    Convert every labels_final/*.txt file to a same-name CSV file.
    The CSV file is saved in the same labels_final folder.
    """
    if not output_run_dir.exists():
        raise FileNotFoundError(f"Output run directory not found: {output_run_dir}")

    txt_files = list(output_run_dir.rglob("labels_final/*.txt"))

    if not txt_files:
        raise FileNotFoundError(
            f"No txt files found under labels_final folders in: {output_run_dir}"
        )

    print(f"Found {len(txt_files)} txt label files.")
    print(f"Output run directory: {output_run_dir}")

    all_records = []

    for txt_path in txt_files:
        # Expected structure:
        # outputs/runs/<run_id>/<model>/<scenario>/labels_final/<image>.txt
        try:
            scenario = txt_path.parents[1].name
            model_name = txt_path.parents[2].name
        except IndexError:
            scenario = "unknown_scenario"
            model_name = "unknown_model"

        records = parse_label_txt(
            txt_path=txt_path,
            model_name=model_name,
            scenario=scenario
        )

        df = pd.DataFrame(records)

        csv_path = txt_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        print(f"Saved: {csv_path}")

        all_records.extend(records)

    # 额外生成一个总表，方便你们自己分析，不影响同学逐图查看
    all_df = pd.DataFrame(all_records)
    all_csv_path = output_run_dir / "all_labels_readable_summary.csv"
    all_df.to_csv(all_csv_path, index=False, encoding="utf-8-sig")

    print("\nConversion completed.")
    print(f"All readable labels summary saved to: {all_csv_path}")


def main():
    convert_all_label_txt_to_csv(OUTPUT_RUN_DIR)


if __name__ == "__main__":
    main()