# AI Evaluations & Benchmark Protocol: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Draft v0.1 · Last updated: 2026-11-25
> Related: [Project Brief](../00-overview/PROJECT_BRIEF.md) · [Models](MODELS.md) · [Testing](../03-engineering/TESTING.md)

---

## 1. Evaluation Philosophy (Why Judges Will Trust Our Numbers)

1. **Zero Contamination:** `data/eval_frozen/test.jsonl` is created locally **before** any Adaption upload or `Invent` job, and is never sent to Adaption training.
2. **Identical Harness:** Both `M-03` (Base `Qwen/Qwen3.5-4B`) and `M-01` (`BhashaPolicy`) are evaluated with the exact same system prompt, decoding parameters (`temperature=0.0` / greedy), and deterministic scorer (`eval/benchmark.py`).
3. **Multi-Dimensional Metrics (Not Just Vibe Checks):**

| Metric | Definition | Target Improvement Over Base |
|---|---|---|
| **Citation F1** | Precision & recall of extracted `[Act, Section X]` citations against gold statutory sections | **+25% to +45% absolute** |
| **Refusal Accuracy** | Precision & recall on `status == "refused"` adversarial/out-of-scope test cases | **≥ 90% accuracy** |
| **JSON Schema Validity** | Percentage of responses containing a parseable JSON block matching all required keys & types | **≥ 98% valid** |
| **Multilingual Parity** | Minimum per-language Citation F1 (`hi`, `ta`, `bn`, `mr`) divided by English (`en`) Citation F1 | **≥ 0.80 parity ratio** |
| **AutoScientist Win Rate** | Head-to-head preference win rate reported by Adaption AutoScientist | **≥ 75%** |

---

## 2. Frozen Test Set Composition (`data/eval_frozen/`)

- **Starter Dev/Smoke Set (`sample_test.jsonl`):** 15 deterministic test cases (3 per language across `en`, `hi`, `ta`, `bn`, `mr` covering grounded, multi-hop, and adversarial refusal cases) used for CI and scorer verification.
- **Full Benchmark Set (`test.jsonl` — generated via `scripts/build_frozen_eval.py`):** 100 stratified, verified contamination-free cases (20 per language × 5 languages):
  - `70%` (14/language) Grounded single-section & multi-hop statutory QA across all 4 official Acts
  - `30%` (6/language) Out-of-scope, missing-context, bypass-compliance, non-existent section, and prompt-injection adversarial refusal traps
- **Reproducible Notebook:** `notebooks/benchmark_and_demo.ipynb` runs both Base `Qwen/Qwen3.5-4B` and `BhashaPolicy` on Kaggle/Colab T4 GPUs.

---

## 3. Running the Benchmark

```bash
# Score existing model prediction JSONL files (offline deterministic CI check)
python eval/benchmark.py --gold data/eval_frozen/sample_test.jsonl --preds artifacts/preds_base.jsonl artifacts/preds_bhashapolicy.jsonl

# Run live inference + scoring (requires transformers/peft + GPU or hosted endpoint)
python eval/benchmark.py --gold data/eval_frozen/test.jsonl --model-id Qwen/Qwen3.5-4B --adapter-dir artifacts/v5_checkpoint --load-in-4bit
```

---

## 4. Verified 100-Sample Benchmark Results (RTX 5060 4-bit, `temperature=0.0`, `max_new_tokens=1024`, `repetition_penalty=1.05`, `no_repeat_ngram_size=0`)

| Model | Samples | Strict Citation F1 | Section/Clause F1 | Status/Refusal Acc | Refusal Recall | JSON Validity | Multilingual Parity |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_qwen3.5_4b` | 100 | 77.67% | 77.90% | 77.00% | 70.00% | 80.00% | **0.91** |
| `bhashapolicy_v1_1024` | 100 | 72.33% | 81.10% | 85.00% | 83.33% | 89.00% | 0.72 |
| `bhashapolicy_v4` | 100 | 70.67% | 85.24% | 87.00% | 73.33% | 92.00% | 0.81 |
| `bhashapolicy_v5` (`4B`, `2 ep`) | 100 | 73.43% | **86.57%** | 92.00% | 80.00% | 94.00% | 0.87 |
| **`bhashapolicy_v6`** (`4B`, `3 ep`) | 100 | **77.86%** | 82.14% | 83.00% | 80.00% | 87.00% | 0.76 |
| **`bhashapolicy_9b`** (`9B <10B`) | 100 | 72.24% | 75.67% | **98.00%** | **93.33%** | **99.00%** | 0.87 |

### Per-Language Breakdown (`base_qwen3.5_4b` vs. `bhashapolicy_v6` `4B` vs. `bhashapolicy_9b`)

| Language | Base Cit. F1 | `v6` Cit. F1 | `9B` Cit. F1 | Base Status | `v6` Status | `9B` Status | Base JSON | `v6` JSON | `9B` JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bn` | 77.86% | 67.86% | **78.57%** | 90.00% | 80.00% | **100.00%** | 90.00% | 85.00% | **100.00%** |
| `en` | 82.14% | **89.29%** | 75.00% | 80.00% | 95.00% | **100.00%** | 85.00% | **100.00%** | **100.00%** |
| `hi` | 74.76% | **77.38%** | 65.71% | 70.00% | 80.00% | **100.00%** | 75.00% | 85.00% | **100.00%** |
| `mr` | 76.19% | **79.76%** | 76.67% | 90.00% | 85.00% | **95.00%** | 90.00% | 90.00% | **95.00%** |
| `ta` | 77.38% | 75.00% | 65.24% | 55.00% | 75.00% | **95.00%** | 60.00% | 75.00% | **100.00%** |

### Key Decoding & Error-Analysis Findings
1. **4B Edge (`v6`) vs. 9B Flagship (`<10B`) Tradeoff:** `bhashapolicy_v6` (`Qwen/Qwen3.5-4B`) beats Base on overall Strict Citation F1 (`77.86%` vs. `77.67%`, reaching **`89.29%`** in English) as well as Status Accuracy (`83%` vs. `77%`), Refusal Recall (`80%` vs. `70%`), and JSON Validity (`87%` vs. `80%`). Scaling to **`bhashapolicy_9b`** (`Qwen/Qwen3.5-9B`, `M-02 <10B`) pushes **Status/Refusal Accuracy to `98.00%` (+21%)**, **Refusal Recall to `93.33%` (+23.33%)**, and **JSON Schema Validity to `99.00%` (+19%)** (`100%` JSON in `bn`/`en`/`hi`/`ta`), with **`0.87`** Multilingual Parity.
2. **Exact Section/Clause Grounding vs. Strict Act-Name Alias Penalty:** Ignoring Act short-name aliases (`CPA 2019`, `CP Act 2019`, or localized Hindi/Tamil Act titles emitted by `9B` on `hi-g12`/`ta-g14`), `v5` reached **`86.57%` Section/Clause F1** (`+8.67%` over Base) and `v6` reached **`82.14%`**.
3. **Decoding Ablations Caught During Evaluation:**
   - `no_repeat_ngram_size=6` in Hugging Face `generate()` checks input tokens too, blocking `"status": "grounded"` and prompt Act strings and dropping `v4` strict scores to `0.00%` until set to `0`.
   - `repetition_penalty=1.12` tested on `Base` (`test.jsonl`) improved `Base` Status Accuracy to `92.00%` / JSON Validity to `100.00%`, but penalized repeated statutory tags in prose+JSON and collapsed `Base` Citation F1 to `51.14%` (`bn` `32.14%`, Parity `0.60`); keeping `repetition_penalty=1.05` across all models preserved a fair, citation-safe harness.

![Overall Benchmark Comparison](../assets/benchmarks/overall_comparison.png)
![Multilingual Breakdown](../assets/benchmarks/multilingual_breakdown.png)
![Iteration Progression](../assets/benchmarks/iteration_progression.png)
