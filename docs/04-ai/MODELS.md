# AI Models: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Draft v0.1 · Last updated: 2026-11-25
> Related: [Project Brief](../00-overview/PROJECT_BRIEF.md) · [Data Pipeline](DATA_PIPELINE.md) · [AI Evals](AI_EVALS.md)

---

## 1. Model Registry (`M-01`–`M-03`)

| ID | Base Model | Provider / Family | Params | Training Method | Min Rows | Context (SFT) | Reasoning? | Role |
|---|---|---|---|---|---|---|---|---|
| `M-01` | `Qwen/Qwen3.5-4B` | Qwen | 4B | LoRA SFT (`AutoScientist`) | 1,000 | Verified via `list_models()` | Yes | **Primary BhashaPolicy model** (Tiny AutoScientist `<10B`) |
| `M-02` | `Qwen/Qwen3.5-9B` | Qwen | 9B | LoRA (`sft`, `dpo`) | 1,000 | Verified live | No | Secondary `<10B` comparison if credits permit |
| `M-03` | `Qwen/Qwen3.5-4B` (Unadapted) | Qwen | 4B | Zero-shot / Prompted | — | — | Yes | **Frozen Baseline** for measurable delta proof |

---

## 2. Why `Qwen/Qwen3.5-4B` (`M-01`) Was Chosen

1. **Tiny AutoScientist (`<10B`):** Deploys cleanly on free Kaggle T4/P100 GPUs, Colab, or local consumer hardware (8–16 GB VRAM), maximizing real-world applicability for civic/MSME edge deployments.
2. **Native Reasoning Support:** Adaption's supported-models matrix marks `Qwen/Qwen3.5-4B` with `reasoning: true`, allowing us to pair it with `reasoning_traces` in Adaptive Data so the model verifies the statutory clause *before* emitting the citation and JSON summary.
3. **Strong Multilingual Foundation:** Pretrained across Indic scripts (`Devanagari`, `Tamil`, `Bengali`), giving `Expand` + `Localize` high leverage on citation retention across `en`, `hi`, `ta`, `bn`, `mr`.
4. **Low Row Minimum (`1,000` rows):** Leaves ample credit budget for two iterative AutoScientist runs (`v1` and `v2`) out of our 1,250 credits.

---

## 3. AutoScientist Runs & Final Selected Models (`<10B`)

- **Flagship `<10B` Model (`bhashapolicy_9b`, `M-02`):** Run `0a7e2dc4-8629-4bec-8138-9379b0c7a8e2` on `bhashapolicy-v6-master` (`6fa1b7cc-08aa-42de-bdbf-724ddf78c027`, `1,747` rows, `AdaptYourWorld` voucher → `0` credits).
  - **Hyperparameters (`max_iterations=1`):** `Qwen/Qwen3.5-9B`, `training_type="lora"`, `n_epochs=2.0`, `learning_rate=2e-5`, `lora_r=16`, `lora_alpha=32`, `lora_trainable_modules="all-linear"`, `best_win_rate=0.2883`.
  - **Result (`test.jsonl`):** **`98.00%` Status/Refusal Acc**, **`93.33%` Refusal Recall**, **`99.00%` JSON Validity**, **`0.87` Parity**.
- **Edge `4B` Champion (`bhashapolicy_v6`, `M-01`):** Run `37166f79-422f-4da6-a6fc-c8caf18b6a55` on `bhashapolicy-v6-master` (`AdaptYourWorld` voucher → `0` credits).
  - **Hyperparameters (`max_iterations=1`):** `Qwen/Qwen3.5-4B`, `training_type="lora"`, `n_epochs=3.0`, `learning_rate=3e-5`, `lora_r=32`, `lora_alpha=64`, `best_win_rate=0.2622`.
  - **Result (`test.jsonl`):** **`77.86%` Strict Citation F1** (beats Base `77.67%`; English `89.29%`), **`83.00%` Status Acc**, **`87.00%` JSON Validity**.
- **Earlier Exploration Runs Logged for Reproducibility:**
  - `v1` (`2c712b20-efab-4417-9eab-562b72ab8f1e`, dataset `37750b53...`, `best_win_rate=0.5494`)
  - `v2` (`89be5f4e-43cc-4e11-85af-0e4d959f0275`, dataset `28e1b16b...`, `best_win_rate=0.4209`, overfit at `n_epochs=7.0`)
  - `v3` (`479bf581-bb41-4b49-a875-2950a5b6f6b6`, dataset `6e5fe285...`, `best_win_rate=0.3995`)
  - `v4` (`ae8b4667-5bc5-44c5-8293-e6bfdd849618`, dataset `c6b95be8...`, `best_win_rate=0.2821`)
  - `v5` (`afacf01a-093f-4a0f-a602-bc0cd1ef309a`, dataset `917a1354...`, `n_epochs=2.0`, `lr=2e-5`, `best_win_rate=0.3545`; `92.00%` Status Acc / `94.00%` JSON / `86.57%` Section-Clause F1)
- **Important Architecture Note:** Adaption trains both `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` under `Qwen3_5ForConditionalGeneration`; inference (`src/bhashapolicy/inference.py`, `eval/benchmark.py`, and `app.py`) inspects adapter `config.json` and loads `AutoModelForImageTextToText` so 100% of LoRA weights attach cleanly (`--single-gpu` pins 9B 4-bit cleanly onto 8 GB GPUs without PEFT meta-offload issues).
