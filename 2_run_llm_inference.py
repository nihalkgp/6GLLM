"""Inject filtered TeleTables questions into each LLM and save answers incrementally.

Ready to run on hpclab05 for all 3 active models:
  - gemma4:12b     (live local Ollama call -> http://localhost:11434)
  - qwen3.5:9b     (live local Ollama call -> http://localhost:11434)
  - gemini         (live Google Gemini Flash-Lite API with rate-limit pacing & retries)

Placeholder callers (for later once OpenAI / HF telecom models are ready):
  - gpt-5          (OpenAI API placeholder)
  - telecomgpt-v01 (KU-DFI/telecomgpt-v01 placeholder)
  - telecomgpt-r1  (KU-DFI/TelecomGPT-R1 placeholder)

Setup before running Gemini:
    pip install google-genai
    export GEMINI_API_KEY="your_actual_key_here"

Usage:
    # Full 100-question run across all 3 models (safe to run under nohup; auto-resumes):
    python3 2_run_llm_inference.py \
        --dataset difficult_teletables.json \
        --tables-dir TeleTables/tables \
        --table-format md \
        --models gemma4:12b qwen3.5:9b gemini \
        --gemini-model gemini-3.5-flash-lite \
        --gemini-delay 4.5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any


# =============================================================================
# Configuration
# =============================================================================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Recommended: set GEMINI_API_KEY in your shell (`export GEMINI_API_KEY="..."`)
# or paste it below in place of YOUR_GEMINI_API_KEY_HERE.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_API_KEY_HERE")
GPT5_MODEL_NAME = "gpt-5"
TELECOMGPT_V01_MODEL_ID = "KU-DFI/telecomgpt-v01"
TELECOMGPT_R1_MODEL_ID = "KU-DFI/TelecomGPT-R1"

PLACEHOLDER_MODELS = {"gpt-5", "telecomgpt-v01", "telecomgpt-r1"}


# =============================================================================
# Table Loading & Prompt Formatting
# =============================================================================
def load_table_text(
    table_id: str,
    tables_dir: Path | None,
    table_format: str,
) -> str:
    """Load the table file matching `table_id` (e.g., t_75.md or t_75.html)."""
    if tables_dir is None:
        return (
            f"[Table '{table_id}' not attached: pass --tables-dir pointing to "
            f"the TeleTables {table_format.upper()} files.]"
        )

    candidates = [
        tables_dir / f"{table_id}.{table_format}",
        tables_dir / f"{table_id}.md",
        tables_dir / f"{table_id}.html",
        tables_dir / f"{table_id}.json",
        tables_dir / f"{table_id}.txt",
    ]
    for path in candidates:
        if path.exists():
            return path.read_text(encoding="utf-8").strip()

    for ext in (table_format, "md", "html", "json", "txt"):
        matches = list(tables_dir.rglob(f"{table_id}.{ext}"))
        if matches:
            return matches[0].read_text(encoding="utf-8").strip()

    return f"[Table file for '{table_id}' not found in {tables_dir}]"


def build_prompt(item: dict[str, Any], table_text: str) -> str:
    """Create a standardized prompt requesting both answer index and reasoning."""
    choices = item.get("choices", [])
    formatted_choices = "\n".join(
        f"{idx}. {choice}" for idx, choice in enumerate(choices)
    )

    return (
        "You are a telecommunications engineering expert analyzing 3GPP technical tables.\n"
        "Use the provided table to answer the multiple-choice question.\n\n"
        f"Document: {item.get('document_title', 'N/A')}\n"
        f"Table Title: {item.get('table_title', 'N/A')} (ID: {item.get('table_id', 'N/A')})\n"
        f"Table Content:\n{table_text}\n\n"
        f"Question:\n{item['question']}\n\n"
        f"Options (0-indexed):\n{formatted_choices}\n\n"
        "Respond ONLY with a valid JSON object using this exact schema:\n"
        '{"answer_index": <integer from 0 to 4>, "reason": "<concise step-by-step justification>"}'
    )


def parse_llm_response(
    raw_response: str,
    num_choices: int = 5,
) -> tuple[int | None, str, bool]:
    """Extract (predicted_index, reason, parse_ok) from a model's raw output."""
    text = re.sub(r"<think>.*?</think>", "", raw_response, flags=re.DOTALL).strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        json_candidate = fenced.group(1)
    else:
        braces = re.findall(r"\{[^{}]*\"answer_index\"[^{}]*\}", text, flags=re.DOTALL)
        json_candidate = braces[-1] if braces else text

    try:
        parsed = json.loads(json_candidate)
        if isinstance(parsed, dict) and "answer_index" in parsed:
            idx = int(parsed["answer_index"])
            if 0 <= idx < num_choices:
                return idx, str(parsed.get("reason", "")).strip(), True
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    match = re.search(
        r'"?answer_index"?\s*[:=]\s*([0-9]+)', text, flags=re.IGNORECASE
    )
    if match:
        idx = int(match.group(1))
        if 0 <= idx < num_choices:
            return idx, text, True

    return None, text, False


# =============================================================================
# Live Ollama Caller (gemma4:12b, qwen3.5:9b, or any local Ollama tag)
# =============================================================================
def call_ollama(model_name: str, prompt: str) -> tuple[str, str]:
    """Send prompt to local Ollama server and return (content, thinking)."""
    try:
        from ollama import Client
    except ImportError as exc:
        raise ImportError(
            "The 'ollama' Python package is not installed. Run: pip install ollama"
        ) from exc

    client = Client(host=OLLAMA_HOST)
    response = client.chat(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    message = response.message
    content = (message.content or "").strip()
    thinking = (getattr(message, "thinking", None) or "").strip()
    return content, thinking


# =============================================================================
# Live Gemini API Caller (Flash-Lite with throttling protection & retries)
# =============================================================================
_GEMINI_CLIENT: Any = None


def _get_gemini_client() -> Any:
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is not None:
        return _GEMINI_CLIENT

    if not GEMINI_API_KEY or GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        raise ValueError(
            "GEMINI_API_KEY is not set. Run `export GEMINI_API_KEY=\"...\"` "
            "or paste your key into GEMINI_API_KEY in 2_run_llm_inference.py."
        )

    try:
        from google import genai
    except ImportError as exc:
        raise ImportError(
            "The 'google-genai' package is not installed. Run: pip install google-genai"
        ) from exc

    _GEMINI_CLIENT = genai.Client(api_key=GEMINI_API_KEY)
    return _GEMINI_CLIENT


def _extract_retry_seconds(err_msg: str) -> float | None:
    """Parse server-suggested retry delay (e.g., 'Please retry in 42.5s')."""
    match = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", err_msg, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def call_gemini(
    prompt: str,
    gemini_model: str,
    max_retries: int = 6,
) -> tuple[str, str]:
    """Call Gemini Flash-Lite with exponential backoff on 429/503 throttling."""
    from google.genai import types

    client = _get_gemini_client()
    backoff_schedule = [15, 30, 60, 90, 120, 180]

    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            return (response.text or "").strip(), ""
        except Exception as exc:
            err_str = str(exc)
            is_retryable = any(
                token in err_str.upper()
                for token in (
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "RATE_LIMIT",
                    "QUOTA",
                    "503",
                    "500",
                    "UNAVAILABLE",
                    "TIMEOUT",
                    "DEADLINE_EXCEEDED",
                )
            )
            if not is_retryable or attempt >= max_retries:
                raise

            suggested = _extract_retry_seconds(err_str)
            wait_sec = (suggested + 2.0) if suggested is not None else backoff_schedule[
                min(attempt, len(backoff_schedule) - 1)
            ]
            # Add small jitter so retries don't collide
            wait_sec += random.uniform(0.5, 2.5)
            print(
                f"[gemini] Throttled/transient error (attempt {attempt + 1}/{max_retries}). "
                f"Sleeping {wait_sec:.1f}s before retry..."
            )
            time.sleep(wait_sec)

    raise RuntimeError("Gemini call failed after maximum retries.")


# =============================================================================
# Placeholder Callers (for gpt-5, telecomgpt-v01, telecomgpt-r1)
# =============================================================================
def _placeholder_mock_response(
    model_name: str, question_id: str, num_choices: int
) -> tuple[str, str]:
    rng = random.Random(f"{model_name}:{question_id}")
    chosen_idx = rng.randrange(num_choices)
    payload = {
        "answer_index": chosen_idx,
        "reason": f"[PLACEHOLDER OUTPUT from {model_name}] Replace with real inference call.",
    }
    return json.dumps(payload), ""


def call_model(
    model_name: str,
    prompt: str,
    question_id: str,
    num_choices: int,
    gemini_model: str,
    gemini_max_retries: int,
) -> tuple[str, str]:
    """Route to Gemini API, Ollama, or placeholder callers."""
    if model_name == "gemini":
        return call_gemini(prompt, gemini_model=gemini_model, max_retries=gemini_max_retries)
    if model_name in PLACEHOLDER_MODELS:
        return _placeholder_mock_response(model_name, question_id, num_choices)
    return call_ollama(model_name, prompt)


def safe_filename(model_name: str) -> str:
    """Convert model tags like 'gemma4:12b' into safe filenames ('gemma4_12b')."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)


# =============================================================================
# Inference Loop with Incremental Saving & Resume Support
# =============================================================================
def load_completed_ids(output_file: Path) -> set[str]:
    """Read already-saved question_ids so interrupted runs can safely resume."""
    completed: set[str] = set()
    if not output_file.exists():
        return completed

    with output_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if "question_id" in record:
                    completed.add(str(record["question_id"]))
            except json.JSONDecodeError:
                continue
    return completed


def run_inference_for_model(
    model_name: str,
    questions: list[dict[str, Any]],
    tables_dir: Path | None,
    table_format: str,
    output_dir: Path,
    gemini_model: str,
    gemini_delay: float,
    gemini_max_retries: int,
) -> Path:
    """Run all questions for a single model and append each answer to JSONL."""
    display_name = gemini_model if model_name == "gemini" else model_name
    output_file = output_dir / f"{safe_filename(display_name)}_answers.jsonl"
    completed_ids = load_completed_ids(output_file)

    skipped = 0
    processed = 0
    total = len(questions)

    with output_file.open("a", encoding="utf-8") as out_f:
        for idx, item in enumerate(questions):
            qid = str(item.get("question_id", f"q_{idx:04d}"))
            if qid in completed_ids:
                skipped += 1
                continue

            table_id = str(item.get("table_id", ""))
            table_text = load_table_text(table_id, tables_dir, table_format)
            prompt = build_prompt(item, table_text)
            num_choices = len(item.get("choices", [])) or 5

            start_t = time.perf_counter()
            try:
                raw_output, thinking_trace = call_model(
                    model_name=model_name,
                    prompt=prompt,
                    question_id=qid,
                    num_choices=num_choices,
                    gemini_model=gemini_model,
                    gemini_max_retries=gemini_max_retries,
                )
            except Exception as exc:
                print(
                    f"[{display_name}] Stopped at {qid} due to error: {exc}\n"
                    f"Progress saved ({processed + skipped}/{total}). "
                    "Re-run the same command later to resume from this exact question."
                )
                return output_file

            elapsed_s = round(time.perf_counter() - start_t, 2)
            pred_idx, reason, parse_ok = parse_llm_response(raw_output, num_choices)

            record = {
                "question_id": qid,
                "model": display_name,
                "table_id": table_id,
                "predicted_answer": pred_idx,
                "reason": reason,
                "thinking": thinking_trace,
                "parse_ok": parse_ok,
                "latency_sec": elapsed_s,
                "raw_response": raw_output,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            processed += 1
            print(
                f"[{display_name}] ({processed + skipped}/{total}) "
                f"{qid} -> pred={pred_idx} (parse_ok={parse_ok}, {elapsed_s}s)"
            )

            # Pace Gemini requests proactively so free-tier RPM limits aren't tripped
            if model_name == "gemini" and gemini_delay > 0 and (processed + skipped) < total:
                time.sleep(gemini_delay)

    print(
        f"[{display_name}] DONE: processed={processed}, skipped={skipped} -> {output_file}"
    )
    return output_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TeleTables questions through Ollama and Gemini Flash-Lite."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("difficult_teletables.json"),
        help="Path to the filtered difficult questions JSON.",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=None,
        help="Directory containing TeleTables table files named <table_id>.<ext>.",
    )
    parser.add_argument(
        "--table-format",
        choices=["md", "html", "json", "txt"],
        default="md",
        help="Preferred table file extension inside --tables-dir (default: md).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write per-model JSONL answer files (default: results).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gemma4:12b", "qwen3.5:9b", "gemini"],
        help="Models to run (default: gemma4:12b qwen3.5:9b gemini).",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default=DEFAULT_GEMINI_MODEL,
        help=f"Exact Gemini model ID to call (default: {DEFAULT_GEMINI_MODEL}).",
    )
    parser.add_argument(
        "--gemini-delay",
        type=float,
        default=4.5,
        help="Seconds to pause between Gemini requests to avoid RPM throttling (default: 4.5).",
    )
    parser.add_argument(
        "--gemini-max-retries",
        type=int,
        default=6,
        help="Max retries with backoff on 429/503 throttling errors (default: 6).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of questions (e.g., --limit 5 for a dry run).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.dataset.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    if args.limit > 0:
        questions = questions[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(questions)} questions from {args.dataset}")

    for model_name in args.models:
        run_inference_for_model(
            model_name=model_name,
            questions=questions,
            tables_dir=args.tables_dir,
            table_format=args.table_format,
            output_dir=args.output_dir,
            gemini_model=args.gemini_model,
            gemini_delay=args.gemini_delay,
            gemini_max_retries=args.gemini_max_retries,
        )


if __name__ == "__main__":
    main()