# Hackathon Plan: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Draft v0.1 · Last updated: 2026-11-25
> Related: [Project Brief](PROJECT_BRIEF.md) · [Data Pipeline](../04-ai/DATA_PIPELINE.md) · [AI Evals](../04-ai/AI_EVALS.md) · [Pitch](PITCH.md)

---

## 1. Key Dates & Hard Deadlines

| Milestone | Window / Date (IST) | Action Required |
|---|---|---|
| **Week 1 Challenge Window** | Nov 23 – Nov 28, 2026 | Run initial Adaptive Data (`Forge` + `Invent` + `Blueprint` + `Localize`), inspect `Diagnosis` & `Visualize`, post Week 1 build update on LinkedIn tagging **Adaption** & **HackCulture** (Prize: Logitech MX Keypad) |
| **Week 2 Challenge Window** | Nov 29 – Dec 05, 2026 | Attend **AMA #1 (Dec 3, 6:00 PM)**, apply Visualize fixes to v2 dataset, launch **AutoScientist Run #1**, run Base vs. v1 benchmark, post Week 2 LinkedIn update (Prize: Logitech MX Master 4) |
| **Week 3 Challenge Window** | Dec 06 – Dec 12, 2026 | **AutoScientist Run #2** / ablation, finalize frozen benchmark & error analysis, post Week 3 LinkedIn update (Prize: Marshall Speaker) |
| **Final Submission Window** | Dec 10 (6:00 PM) – Dec 17 (11:59 PM), 2026 | Attend **AMA #2 (Dec 16, 6:00 PM)**, publish open weights & datasets to **Hugging Face + Kaggle**, verify links & Model Cards, lock submission before Dec 17 |
| **Judging & Results** | Dec 18 – Dec 21, 2026 | Evaluations (Dec 18–19) → Top 10 Announced (Dec 19, 11 AM–6 PM) → Top 3 Winners Announced (Dec 21) |

---

## 2. Credit Budget Plan (1,250 Credits Cap)

> [!IMPORTANT]
> Rules state no additional credits are provided beyond initial signup (`1,250` claimed) + social/weekly bonuses. Every Adaptive Data script enforces `estimate=True` dry-run confirmation before launch.

| Phase | Target Window | Credit Cap | Planned Operations |
|---|---|---|---|
| **Phase 1: Core Data & Week 1** | Nov 25 – Nov 28 | **200–300** | `Forge` PDF extraction (DPDP 2023, Consumer Protection 2019, RBI Ombudsman 2021, RTI 2005) + `Invent` adversarial traps + `Blueprint` + `Localize` (`hi`, `ta`, `bn`, `mr`) |
| **Phase 2: Visualize Fixes & AS v1** | Nov 29 – Dec 05 | **450–500** | Refine weak language/refusal slices discovered in **Visualize** + `AutoScientist` Run #1 (`Qwen/Qwen3.5-4B`, `max_iterations=3`) |
| **Phase 3: AS v2 & Ablation** | Dec 06 – Dec 12 | **350–400** | Hard-negative augmentation + `AutoScientist` Run #2 (tuned hyperparameters / diversity ratio) |
| **Reserve Buffer** | Dec 13 – Dec 17 | **100–150** | Emergency re-run or final verification |

---

## 3. Critical Path & Day-by-Day Execution

### Days 1–4 (Nov 25 – Nov 28 · Week 1 Sprint)
1. Configure `.env` with `ADAPTION_API_KEY`, `HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`.
2. Download official public Indian statutory PDFs into `data/raw/` and construct `data/eval_frozen/test.jsonl` (strictly excluded from training).
3. Run `scripts/01_prepare_data.py --estimate` → verify credit cost → launch `v1` Adaptive Data pipeline.
4. Open `v1` dataset in **Adaption Web UI → Diagnosis & Visualize**:
   - Capture Diagnosis score, letter grade, and domain percentile.
   - Run 4+ plain-language Visualize queries, click bar slices to inspect raw rows, save screenshots in `docs/assets/visualize/`.
5. Publish **Week 1 LinkedIn post** (before Nov 28) showing the problem, Forge+Blueprint+242-lang pipeline, and Visualize chart, tagging **Adaption** and **HackCulture**.

### Week 2 (Nov 29 – Dec 05)
1. Apply Visualize findings into `v2` dataset (fix citation formatting / refusal balance / Indic parity) and combine Forge + Invent datasets via `datasets.combine`.
2. **Cost-check AutoScientist in Web UI first:** Open the AutoScientist wizard (`adaptionlabs.ai/app`) to Step 5 (Order Summary) to verify exact credit cost before launching `scripts/02_run_autoscientist.py` (`Qwen/Qwen3.5-4B`, Tiny AutoScientist `<10B`) and downloading `best-checkpoint.tgz`.
3. Run `eval/benchmark.py` (on Kaggle/Colab T4 GPU or local GPU) comparing **Base `Qwen/Qwen3.5-4B`** vs. **BhashaPolicy** on the full 100-sample `data/eval_frozen/test.jsonl`.
4. Attend AMA #1 (Dec 3) and publish **Week 2 LinkedIn post** with real benchmark gains.

### Week 3 & Submission (Dec 06 – Dec 17)
1. Run `AutoScientist` iterations with targeted hard negatives and `Qwen/Qwen3.5-9B` (`M-02`, `<10B`) comparison.
2. Run `scripts/03_release_hf_kaggle.py` to publish open weights, dataset artifacts, and Model Cards to **Hugging Face** and **Kaggle**.
3. Verify both public URLs, run fresh-environment reproduction test, and submit on HackCulture before **Dec 17, 11:59 PM**.

---

## 4. Cut List If Behind Schedule

1. **First to cut:** Extra DPO pass if credit reserve approaches floor.
2. **Second to cut:** Reduce `Localize` from 5 languages to 3 highest-impact languages (`en`, `hi`, `ta`) while keeping full eval coverage.
3. **Never cut:** Frozen contamination-free eval (`F-07`), Web UI `Visualize` audit (`F-05`), `AutoScientist` open-weight export (`F-06`), and dual **Hugging Face + Kaggle** release (`F-08`).

---

## 5. Submission Checklist (Mapped to Judging Criteria)

- [x] **Measurable improvement over baseline:** Base vs. BhashaPolicy table + PNG charts on `data/eval_frozen/test.jsonl`
- [x] **Adapted dataset quality:** Before/after Adaption Diagnosis + `v1 → v6` Visualize provenance (`docs/04-ai/VISUALIZE_AUDIT.md`)
- [x] **Real-world impact:** Grounded citizen/MSME regulatory QA across 5 languages + interactive `app.py` demo
- [x] **Full Adaption stack used:** Verified runs from **Adaptive Data**, **AutoScientist**, and **Visualize**
- [x] **Open release:** Live public **Hugging Face** (`Rish132/bhashapolicy-qwen3.5-4b`, `Rish132/bhashapolicy-qwen3.5-9b`, `bhashapolicy-multilingual-civic-qa`) + **Kaggle** (`rish2103/bhashapolicy-qwen3-5-4b`, `rish2103/bhashapolicy-qwen3-5-9b`, `bhashapolicy-multilingual-civic-qa`) + benchmark charts + reproducible scripts & notebook
