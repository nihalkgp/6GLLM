from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_ground_truth(dataset_path: Path) -> dict[str, dict[str, Any]]:
    """Load ground-truth questions keyed by question_id."""
    with dataset_path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    gt_map: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(records):
        qid = str(item.get("question_id", f"q_{idx:04d}"))
        gt_map[qid] = item
    return gt_map


def load_model_answers(answer_path: Path) -> list[dict[str, Any]]:
    """Load model predictions from either a .jsonl or .json file."""
    if answer_path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        with answer_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    with answer_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {answer_path}")
    return data


def evaluate_model(
    model_name: str,
    predictions: list[dict[str, Any]],
    ground_truth: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare one model's predictions against ground truth."""
    pred_by_qid = {str(p["question_id"]): p for p in predictions if "question_id" in p}

    total = len(ground_truth)
    answered = 0
    correct = 0
    unparsed = 0
    missing = 0
    detailed_rows: list[dict[str, Any]] = []

    for qid, gt in ground_truth.items():
        gt_idx = int(gt["answer"])
        choices = gt.get("choices", [])
        gt_text = choices[gt_idx] if 0 <= gt_idx < len(choices) else ""

        pred_record = pred_by_qid.get(qid)
        if pred_record is None:
            missing += 1
            pred_idx = None
            pred_text = ""
            is_correct = False
            parse_ok = False
            reason = ""
        else:
            answered += 1
            raw_pred = pred_record.get("predicted_answer")
            parse_ok = bool(pred_record.get("parse_ok", raw_pred is not None))
            reason = str(pred_record.get("reason", ""))

            if raw_pred is None or not parse_ok:
                unparsed += 1
                pred_idx = None
                pred_text = ""
                is_correct = False
            else:
                pred_idx = int(raw_pred)
                pred_text = choices[pred_idx] if 0 <= pred_idx < len(choices) else ""
                is_correct = pred_idx == gt_idx
                if is_correct:
                    correct += 1

        detailed_rows.append(
            {
                "model": model_name,
                "question_id": qid,
                "table_id": gt.get("table_id", ""),
                "question": gt.get("question", ""),
                "ground_truth_index": gt_idx,
                "ground_truth_text": gt_text,
                "predicted_index": "" if pred_idx is None else pred_idx,
                "predicted_text": pred_text,
                "is_correct": is_correct,
                "parse_ok": parse_ok,
                "model_reason": reason,
                "ground_truth_explanation": gt.get("explanation", ""),
            }
        )

    accuracy_pct = round((correct / total) * 100, 2) if total > 0 else 0.0
    summary = {
        "model": model_name,
        "correct": correct,
        "total_questions": total,
        "answered": answered,
        "missing": missing,
        "unparsed": unparsed,
        "accuracy_pct": accuracy_pct,
    }
    return summary, detailed_rows


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    """Print a clean ASCII summary table to stdout."""
    header = (
        f"{'Model':<18} | {'Correct':>7} | {'Total':>5} | "
        f"{'Unparsed':>8} | {'Missing':>7} | {'Accuracy':>9}"
    )
    print("\n" + header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s['model']:<18} | {s['correct']:>7} | {s['total_questions']:>5} | "
            f"{s['unparsed']:>8} | {s['missing']:>7} | {s['accuracy_pct']:>8.2f}%"
        )
    print()


def save_bar_chart(summaries: list[dict[str, Any]], chart_path: Path) -> None:
    """Generate a horizontal accuracy bar chart matching the lab's slide layout."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Info] matplotlib not installed; skipping chart generation.")
        return

    models = [s["model"] for s in summaries]
    accuracies = [s["accuracy_pct"] for s in summaries]
    labels = [f"{s['accuracy_pct']:.2f}% ({s['correct']}/{s['total_questions']})" for s in summaries]

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bars = ax.barh(models[::-1], accuracies[::-1], height=0.55)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("TeleTables (Difficult Subset) — Model Accuracy Comparison")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, label in zip(bars, labels[::-1]):
        ax.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(chart_path, dpi=180)
    plt.close(fig)
    print(f"Saved comparison chart -> {chart_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score LLM answer files against TeleTables ground truth."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("difficult_teletables.json"),
        help="Path to the filtered difficult questions JSON.",
    )
    parser.add_argument(
        "--answers-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing per-model *_answers.jsonl or *_answers.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation"),
        help="Directory to write scores_summary.json, error_analysis.csv, and chart.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable generating the matplotlib comparison PNG chart.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ground_truth = load_ground_truth(args.dataset)

    answer_files = sorted(
        list(args.answers_dir.glob("*_answers.jsonl"))
        + list(args.answers_dir.glob("*_answers.json"))
    )
    if not answer_files:
        raise FileNotFoundError(
            f"No '*_answers.jsonl' or '*_answers.json' files found in {args.answers_dir}."
        )

    summaries: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []

    for answer_file in answer_files:
        model_name = answer_file.stem.replace("_answers", "")
        predictions = load_model_answers(answer_file)
        summary, rows = evaluate_model(model_name, predictions, ground_truth)
        summaries.append(summary)
        all_rows.extend(rows)

    summaries.sort(key=lambda s: s["accuracy_pct"], reverse=True)
    print_summary_table(summaries)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = args.output_dir / "scores_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"Saved JSON summary     -> {summary_path}")

    csv_path = args.output_dir / "error_analysis.csv"
    if all_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Saved error analysis   -> {csv_path}")

    if not args.no_plot:
        save_bar_chart(summaries, args.output_dir / "model_comparison.png")


if __name__ == "__main__":
    main()