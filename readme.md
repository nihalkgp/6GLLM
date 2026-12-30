# TeleTables LLM Benchmark

An automated Python evaluation pipeline for comparing general-purpose and telecom-specific Large Language Models (LLMs) on advanced 3GPP table-reasoning tasks from the [TeleTables](https://huggingface.co/datasets/netop/TeleTables) dataset (HiPRC Lab, CSE, IIT Kharagpur).

Instead of simple lookup questions, this benchmark filters strictly for **difficult** multiple-choice questions (`difficult == true`) requiring multi-step interpretation and numerical reasoning over 3GPP technical specification tables.

## Repository Structure

| Path | Description |
| :--- | :--- |
| `1_filter_difficult_questions.py` | Filters `difficult == true` records from `TeleTables/test.json` and samples 100 questions reproducibly (`--seed 42`). |
| `2_run_llm_inference.py` | Automated inference runner (currently **v1**) supporting local Ollama models, Gemini Flash-Lite (with rate-limit pacing and retries), incremental JSONL saving, and auto-resume. |
| `3_score_models.py` | Evaluates model predictions against 0-indexed ground truth and generates summary metrics, error analysis, and comparison plots. |
| `difficult_teletables.json` | Frozen 100-question difficult-only subset used across all models. |
| `results/` | Per-model raw and parsed JSONL prediction logs (`*_answers.jsonl`). |
| `evaluation/` | Aggregated `scores_summary.json`, per-question `error_analysis.csv`, and `model_comparison.png`. |

## v1 Baseline Results (Pre-Fix)

The initial `v1` run evaluated three models on all 100 sampled difficult questions (`NVIDIA RTX 5000 Ada, 32 GB VRAM` for local Ollama models; Google GenAI API for Gemini Flash-Lite):

| Model | Host | Correct | Total | Unparsed | Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `gemini-3.1-flash-lite` | Gemini API | 34 | 100 | 0 | 34.00% |
| `qwen3.5:9b` | Ollama (Local GPU) | 25 | 100 | 2 | 25.00% |
| `gemma4:12b` | Ollama (Local GPU) | 5 | 100 | 88 | 5.00% |

> **Note:** These `v1` numbers are a **diagnostic baseline**, not the true capability of the models. Two pipeline bugs in `v1` (`2_run_llm_inference.py`) caused the low scores and are documented below.

## Known Shortcomings in v1

1. **Table Path Mismatch (Models Answered Blind):**
   In `v1`, `load_table_text()` searched for `<table_id>.md`, whereas `netop/TeleTables` stores tables under `TeleTables/tables/<document_id>/<table_id>/table.md`. Because the files were not matched, the script silently passed a `[Table file not found]` placeholder, forcing all three models to guess from prior 3GPP knowledge rather than reading the tables.
2. **Gemma 4 Output Truncation (88/100 Unparsed):**
   `gemma4:12b` spent Ollama's default output token budget inside its internal `thinking` trace (attempting to recall the missing tables) and hit the token cap before writing any final JSON `content`, leaving `raw_response` empty on 88 questions.
3. **Default Ollama Context Limit:**
   `v1` did not explicitly set `num_ctx` or `num_predict` for Ollama calls, risking silent truncation on large 3GPP Markdown tables.
4. **Pending Benchmark Models:**
   `GPT-5`, [TelecomGPT-v01](https://huggingface.co/KU-DFI/telecomgpt-v01), and [TelecomGPT-R1](https://huggingface.co/KU-DFI/TelecomGPT-R1) are currently stubbed as placeholders in `2_run_llm_inference.py`.

## Planned Fixes for v2

1. **Exact TeleTables Path Loader & Fail-Loud Validation:**
   Update `load_table_text()` to resolve `TeleTables/tables/<document_id>/<table_id>/table.<ext>` directly, print the loaded table character count (`[table=XXXX chars]`) for every question, and raise `FileNotFoundError` immediately if a table is missing so blind runs cannot happen silently.
2. **Structured JSON & Expanded Token Budgets for Ollama:**
   Set `format="json"`, `num_ctx: 16384`, and `num_predict: 4096` in `call_ollama()` (plus fallback extraction from reasoning traces) so large 3GPP tables fit in context and `gemma4:12b` / `qwen3.5:9b` consistently return parseable JSON.
3. **Full v2 Re-Run & Error Analysis:**
   Clear `v1` blind outputs in `results/`, re-run all 100 difficult questions with tables attached across `gemma4:12b`, `qwen3.5:9b`, and `gemini-3.1-flash-lite`, and update `evaluation/` with true table-grounded accuracy and qualitative error analysis.
4. **Model Expansion:**
   Add larger Ollama models (`qwen3.5:27b`, `gemma4:26b`, `gemma4:31b`), `GPT-5`, `TelecomGPT-v01`, and `TelecomGPT-R1` once access is configured.

## Quickstart

```bash
# 1. Install dependencies
pip install ollama google-genai datasets huggingface_hub pandas matplotlib requests

# 2. Download netop/TeleTables (requires Hugging Face read token)
python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='netop/TeleTables', repo_type='dataset', local_dir='TeleTables', token='YOUR_HF_TOKEN')"

# 3. Filter 100 difficult questions
python3 1_filter_difficult_questions.py --input TeleTables/test.json --output difficult_teletables.json --sample-size 100 --seed 42

# 4. Run inference (set GEMINI_API_KEY via environment variable; never commit keys)
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
python3 2_run_llm_inference.py --dataset difficult_teletables.json --tables-dir TeleTables/tables --table-format md --models gemma4:12b qwen3.5:9b gemini --gemini-model gemini-3.1-flash-lite

# 5. Score models and generate comparison chart
python3 3_score_models.py --dataset difficult_teletables.json --answers-dir results --output-dir evaluation
```
