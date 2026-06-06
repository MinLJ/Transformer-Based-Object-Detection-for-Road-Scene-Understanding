from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Project configuration
# ============================================================

PROJECT_ROOT = Path(r"D:\MFE204\CW2")

RESULTS_RUNS_DIR = PROJECT_ROOT / "results" / "runs"
FIGURES_RUNS_DIR = PROJECT_ROOT / "figures" / "runs"

# If you want to analyse a specific run, set RUN_ID manually, for example:
# RUN_ID = "20260530_143526_optimized_conf030_max50"
#
# If RUN_ID = None, the script will automatically use the latest run folder.
RUN_ID = None


# ============================================================
# Manual evaluation settings
# ============================================================

# Treat entries such as "5+" as 5.
PLUS_VALUE = 5

# Failure Severity Score:
# Higher means worse.
#
# Formula:
# failure_severity =
#     false_positive_count
#   + 1.5 * missed_key_object_count
#   + wrong_class_count
#   + 0.5 * redundant_box_level
#   - 0.3 * visual_clarity_score
#
# Reason:
# Missed key objects are weighted more heavily because missing pedestrians,
# vehicles, or traffic signals is more serious for road-scene understanding.
MISS_WEIGHT = 1.5
REDUNDANCY_WEIGHT = 0.5
CLARITY_WEIGHT = 0.3


# ============================================================
# Utility functions
# ============================================================

def get_latest_run_id(results_runs_dir: Path):
    """
    Return the most recently modified run folder name.
    """
    if not results_runs_dir.exists():
        raise FileNotFoundError(f"Results runs directory not found: {results_runs_dir}")

    run_dirs = [p for p in results_runs_dir.iterdir() if p.is_dir()]

    if not run_dirs:
        raise FileNotFoundError(f"No run folders found in: {results_runs_dir}")

    latest_run = max(run_dirs, key=lambda p: p.stat().st_mtime)
    return latest_run.name


def parse_count_value(value):
    """
    Convert manual count values to numeric.

    Examples:
    "5+" -> 5
    "3"  -> 3
    ""   -> 0
    NaN  -> 0
    """
    if pd.isna(value):
        return 0

    text = str(value).strip()

    if text == "":
        return 0

    if text.endswith("+"):
        text = text.replace("+", "").strip()
        try:
            return int(float(text))
        except ValueError:
            return PLUS_VALUE

    try:
        return int(float(text))
    except ValueError:
        return 0


def parse_score_value(value):
    """
    Convert 1-5 score values to numeric.
    Missing values are returned as NaN, because scores should not silently become 0.
    """
    if pd.isna(value):
        return pd.NA

    text = str(value).strip()

    if text == "":
        return pd.NA

    try:
        return float(text)
    except ValueError:
        return pd.NA


def clean_manual_evaluation(df: pd.DataFrame):
    """
    Clean manual evaluation table and compute additional scores.
    """
    required_columns = [
        "run_id",
        "image",
        "scenario",
        "model",
        "useful_detection_score_1_to_5",
        "false_positive_count",
        "missed_key_object_count",
        "wrong_class_count",
        "redundant_box_level_1_to_5",
        "visual_clarity_score_1_to_5",
        "key_failure_type"
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    cleaned = df.copy()

    # Clean numeric score columns.
    score_cols = [
        "useful_detection_score_1_to_5",
        "redundant_box_level_1_to_5",
        "visual_clarity_score_1_to_5"
    ]

    for col in score_cols:
        cleaned[col] = cleaned[col].apply(parse_score_value)
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Clean count columns.
    count_cols = [
        "false_positive_count",
        "missed_key_object_count",
        "wrong_class_count"
    ]

    for col in count_cols:
        cleaned[col] = cleaned[col].apply(parse_count_value)
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0)

    # Fill missing failure type.
    cleaned["key_failure_type"] = (
        cleaned["key_failure_type"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .replace("", "unknown")
    )

    # Compute manual failure severity score.
    cleaned["failure_severity_score"] = (
        cleaned["false_positive_count"]
        + MISS_WEIGHT * cleaned["missed_key_object_count"]
        + cleaned["wrong_class_count"]
        + REDUNDANCY_WEIGHT * cleaned["redundant_box_level_1_to_5"]
        - CLARITY_WEIGHT * cleaned["visual_clarity_score_1_to_5"]
    )

    cleaned["failure_severity_score"] = cleaned["failure_severity_score"].round(4)

    # A simple positive score for easier reading:
    # useful score plus clarity, minus error components.
    cleaned["manual_quality_balance_score"] = (
        cleaned["useful_detection_score_1_to_5"]
        + 0.5 * cleaned["visual_clarity_score_1_to_5"]
        - 0.5 * cleaned["false_positive_count"]
        - MISS_WEIGHT * 0.5 * cleaned["missed_key_object_count"]
        - 0.5 * cleaned["wrong_class_count"]
        - 0.3 * cleaned["redundant_box_level_1_to_5"]
    )

    cleaned["manual_quality_balance_score"] = cleaned["manual_quality_balance_score"].round(4)

    return cleaned


# ============================================================
# Summary generation
# ============================================================

def generate_model_summary(cleaned: pd.DataFrame):
    """
    Generate model-level manual evaluation summary.
    """
    summary = (
        cleaned.groupby("model")
        .agg(
            num_records=("image", "count"),
            num_images=("image", "nunique"),
            avg_useful_detection_score=("useful_detection_score_1_to_5", "mean"),
            avg_false_positive_count=("false_positive_count", "mean"),
            avg_missed_key_object_count=("missed_key_object_count", "mean"),
            avg_wrong_class_count=("wrong_class_count", "mean"),
            avg_redundant_box_level=("redundant_box_level_1_to_5", "mean"),
            avg_visual_clarity_score=("visual_clarity_score_1_to_5", "mean"),
            avg_failure_severity_score=("failure_severity_score", "mean"),
            avg_manual_quality_balance_score=("manual_quality_balance_score", "mean")
        )
        .reset_index()
    )

    numeric_cols = summary.select_dtypes(include="number").columns
    summary[numeric_cols] = summary[numeric_cols].round(4)

    return summary


def generate_scenario_summary(cleaned: pd.DataFrame):
    """
    Generate model + scenario manual evaluation summary.
    """
    summary = (
        cleaned.groupby(["model", "scenario"])
        .agg(
            num_records=("image", "count"),
            num_images=("image", "nunique"),
            avg_useful_detection_score=("useful_detection_score_1_to_5", "mean"),
            avg_false_positive_count=("false_positive_count", "mean"),
            avg_missed_key_object_count=("missed_key_object_count", "mean"),
            avg_wrong_class_count=("wrong_class_count", "mean"),
            avg_redundant_box_level=("redundant_box_level_1_to_5", "mean"),
            avg_visual_clarity_score=("visual_clarity_score_1_to_5", "mean"),
            avg_failure_severity_score=("failure_severity_score", "mean"),
            avg_manual_quality_balance_score=("manual_quality_balance_score", "mean")
        )
        .reset_index()
    )

    numeric_cols = summary.select_dtypes(include="number").columns
    summary[numeric_cols] = summary[numeric_cols].round(4)

    return summary


def generate_image_summary(cleaned: pd.DataFrame):
    """
    Generate per-image manual evaluation summary.
    Useful for selecting failure cases.
    """
    summary = cleaned[
        [
            "run_id",
            "image",
            "scenario",
            "model",
            "useful_detection_score_1_to_5",
            "false_positive_count",
            "missed_key_object_count",
            "wrong_class_count",
            "redundant_box_level_1_to_5",
            "visual_clarity_score_1_to_5",
            "key_failure_type",
            "failure_severity_score",
            "manual_quality_balance_score",
            "main_false_positives",
            "main_missed_objects",
            "comment"
        ]
    ].copy()

    return summary


def generate_failure_type_summary(cleaned: pd.DataFrame):
    """
    Count failure types by model and scenario.
    """
    summary = (
        cleaned.groupby(["model", "scenario", "key_failure_type"])
        .agg(count=("key_failure_type", "count"))
        .reset_index()
    )

    return summary


# ============================================================
# Plotting functions
# ============================================================

def plot_grouped_bar(df, index_col, columns_col, value_col, ylabel, title, output_path):
    """
    Create grouped bar chart.
    """
    pivot_df = df.pivot(index=index_col, columns=columns_col, values=value_col)

    ax = pivot_df.plot(kind="bar", figsize=(10, 5))
    ax.set_title(title)
    ax.set_xlabel(index_col.replace("_", " ").title())
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title=columns_col.replace("_", " ").title())
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved figure: {output_path}")


def plot_model_bar(model_summary, value_col, ylabel, title, output_path):
    """
    Create model-level bar chart.
    """
    ax = model_summary.plot(
        kind="bar",
        x="model",
        y=value_col,
        legend=False,
        figsize=(7, 5)
    )

    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved figure: {output_path}")


def plot_failure_type_distribution(cleaned: pd.DataFrame, output_path: Path):
    """
    Plot failure type count by model.
    """
    count_df = (
        cleaned.groupby(["model", "key_failure_type"])
        .size()
        .reset_index(name="count")
    )

    pivot_df = count_df.pivot(
        index="key_failure_type",
        columns="model",
        values="count"
    ).fillna(0)

    ax = pivot_df.plot(kind="bar", figsize=(10, 5))
    ax.set_title("Failure Type Distribution by Model")
    ax.set_xlabel("Failure Type")
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title="Model")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved figure: {output_path}")


def generate_figures(model_summary, scenario_summary, cleaned, figures_dir: Path):
    """
    Generate all manual evaluation figures.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)

    plot_model_bar(
        model_summary=model_summary,
        value_col="avg_useful_detection_score",
        ylabel="Average Useful Detection Score",
        title="Manual Useful Detection Score by Model",
        output_path=figures_dir / "manual_useful_score_by_model.png"
    )

    plot_model_bar(
        model_summary=model_summary,
        value_col="avg_failure_severity_score",
        ylabel="Average Failure Severity Score",
        title="Manual Failure Severity Score by Model",
        output_path=figures_dir / "manual_failure_severity_by_model.png"
    )

    plot_model_bar(
        model_summary=model_summary,
        value_col="avg_manual_quality_balance_score",
        ylabel="Average Manual Quality Balance Score",
        title="Manual Quality Balance Score by Model",
        output_path=figures_dir / "manual_quality_balance_by_model.png"
    )

    plot_grouped_bar(
        df=scenario_summary,
        index_col="scenario",
        columns_col="model",
        value_col="avg_failure_severity_score",
        ylabel="Average Failure Severity Score",
        title="Manual Failure Severity by Scenario",
        output_path=figures_dir / "manual_failure_severity_by_scenario.png"
    )

    plot_grouped_bar(
        df=scenario_summary,
        index_col="scenario",
        columns_col="model",
        value_col="avg_useful_detection_score",
        ylabel="Average Useful Detection Score",
        title="Manual Useful Detection Score by Scenario",
        output_path=figures_dir / "manual_useful_score_by_scenario.png"
    )

    plot_grouped_bar(
        df=scenario_summary,
        index_col="scenario",
        columns_col="model",
        value_col="avg_visual_clarity_score",
        ylabel="Average Visual Clarity Score",
        title="Manual Visual Clarity by Scenario",
        output_path=figures_dir / "manual_visual_clarity_by_scenario.png"
    )

    plot_failure_type_distribution(
        cleaned=cleaned,
        output_path=figures_dir / "failure_type_distribution.png"
    )


# ============================================================
# Main
# ============================================================

def main():
    print("MFE204TC CW2 - Manual Score Analysis")
    print("=" * 80)

    run_id = RUN_ID if RUN_ID is not None else get_latest_run_id(RESULTS_RUNS_DIR)

    results_dir = RESULTS_RUNS_DIR / run_id
    figures_dir = FIGURES_RUNS_DIR / run_id / "manual_evaluation"

    input_csv = results_dir / "manual_evaluation_template.csv"

    if not input_csv.exists():
        raise FileNotFoundError(f"Manual evaluation file not found: {input_csv}")

    print(f"Run ID: {run_id}")
    print(f"Reading manual evaluation file: {input_csv}")

    df = pd.read_csv(input_csv)

    cleaned = clean_manual_evaluation(df)

    cleaned_path = results_dir / "manual_evaluation_cleaned.csv"
    cleaned.to_csv(cleaned_path, index=False, encoding="utf-8-sig")

    model_summary = generate_model_summary(cleaned)
    scenario_summary = generate_scenario_summary(cleaned)
    image_summary = generate_image_summary(cleaned)
    failure_type_summary = generate_failure_type_summary(cleaned)

    model_summary_path = results_dir / "manual_score_by_model.csv"
    scenario_summary_path = results_dir / "manual_score_by_scenario.csv"
    image_summary_path = results_dir / "manual_score_by_image.csv"
    failure_type_summary_path = results_dir / "failure_type_summary.csv"

    model_summary.to_csv(model_summary_path, index=False, encoding="utf-8-sig")
    scenario_summary.to_csv(scenario_summary_path, index=False, encoding="utf-8-sig")
    image_summary.to_csv(image_summary_path, index=False, encoding="utf-8-sig")
    failure_type_summary.to_csv(failure_type_summary_path, index=False, encoding="utf-8-sig")

    generate_figures(
        model_summary=model_summary,
        scenario_summary=scenario_summary,
        cleaned=cleaned,
        figures_dir=figures_dir
    )

    print("\nSaved manual analysis files:")
    print(f"- {cleaned_path}")
    print(f"- {model_summary_path}")
    print(f"- {scenario_summary_path}")
    print(f"- {image_summary_path}")
    print(f"- {failure_type_summary_path}")

    print("\nModel-level manual score summary:")
    print(model_summary)

    print("\nManual score analysis completed successfully.")
    print(f"Figures saved in: {figures_dir}")


if __name__ == "__main__":
    main()