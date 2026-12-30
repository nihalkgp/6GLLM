from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def load_dataset(input_path: Path) -> list[dict[str, Any]]:
    """Load the raw TeleTables JSON file (expects a JSON array of objects)."""
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(
            f"Expected a JSON list of question objects in {input_path}, "
            f"got {type(data).__name__}."
        )
    return data


def filter_difficult_questions(
    records: list[dict[str, Any]],
    sample_size: int | None = 100,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Keep only difficult questions (difficult == True) and optionally sample N."""
    difficult_items: list[dict[str, Any]] = []

    for idx, item in enumerate(records):
        if item.get("difficult") is True:
            enriched = dict(item)
            # Preserve a stable ID tied to the original dataset index
            enriched.setdefault("question_id", f"q_{idx:04d}")
            enriched.setdefault("original_index", idx)
            difficult_items.append(enriched)

    if not difficult_items:
        raise ValueError(
            "No records with 'difficult': true were found in the input JSON."
        )

    if sample_size is None or sample_size <= 0:
        return difficult_items

    if sample_size >= len(difficult_items):
        print(
            f"[Info] Requested sample_size={sample_size}, but only "
            f"{len(difficult_items)} difficult questions exist. Keeping all."
        )
        return difficult_items

    rng = random.Random(seed)
    sampled = rng.sample(difficult_items, k=sample_size)
    # Sort back by original index for neat, deterministic ordering
    sampled.sort(key=lambda x: x["original_index"])
    return sampled


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter difficult problems from the TeleTables JSON dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("teletables.json"),
        help="Path to the raw TeleTables JSON file (default: teletables.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("difficult_teletables.json"),
        help="Path to save the filtered difficult questions JSON.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=100,
        help="Number of difficult questions to sample (use 0 to keep all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_dataset(args.input)
    total_difficult = sum(1 for r in records if r.get("difficult") is True)

    filtered = filter_difficult_questions(
        records=records,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(filtered, f, indent=2, ensure_ascii=False)

    print(f"Total questions in dataset : {len(records)}")
    print(f"Total difficult questions  : {total_difficult}")
    print(f"Saved questions            : {len(filtered)} -> {args.output}")


if __name__ == "__main__":
    main()