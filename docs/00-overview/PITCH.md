# Pitch, Model Story & Submission Write-Up: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Draft v0.1 · Last updated: 2026-11-25
> Related: [Project Brief](PROJECT_BRIEF.md) · [Hackathon Plan](HACKATHON_PLAN.md) · [AI Evals](../04-ai/AI_EVALS.md)

---

## 1. 30-Second Explanation

**BhashaPolicy** is a 4-billion-parameter (`<10B`) open-weight regulatory and civic compliance specialist built end-to-end on Adaption. General models hallucinate legal sections and fail in Indian languages; using Adaption's **Forge**, **Invent**, **Blueprint**, **242-language Localize**, **Visualize**, and **AutoScientist**, BhashaPolicy turns messy statutory PDFs into a compact model that cites exact sections, refuses ungrounded questions reliably, and runs locally across English, Hindi, Tamil, Bengali, and Marathi.

---

## 2. HackCulture Final Submission Description Template

- **Problem:** Citizens and MSMEs navigating Indian digital privacy (DPDP Act 2023), UPI/banking disputes (RBI Ombudsman 2021), consumer refunds (Consumer Protection Act 2019), and RTI filings need exact, multilingual statutory guidance—yet monolithic models hallucinate section numbers and drop accuracy in Indic languages.
- **Adaption Solution:**
  1. **Adaptive Data (`Forge` + `Invent` + `Blueprint` + `Localize`):** Extracted official statutory PDFs via Forge, synthesized adversarial out-of-scope traps via Invent, enforced `[Act, Section X]` citation and refusal rules via Blueprint + Hallucination Mitigation, and localized across `en`, `hi`, `ta`, `bn`, `mr`.
  2. **Visualize:** Audited dataset quality slice-by-slice in Adaption Visualize to catch Indic citation drift and unbalanced refusal lengths before training.
  3. **AutoScientist (`Qwen/Qwen3.5-4B`):** Co-optimized data mix and LoRA SFT hyperparameters across iterations to maximize head-to-head win rate and deterministic benchmark gains over the base model.
- **Deliverables:**
  - GitHub Repository: `https://github.com/Rish2103/bhashapolicy`
  - Hugging Face Model (`4B` Edge): `https://huggingface.co/Rish132/bhashapolicy-qwen3.5-4b`
  - Hugging Face Model (`9B` `<10B` Flagship): `https://huggingface.co/Rish132/bhashapolicy-qwen3.5-9b`
  - Hugging Face Dataset (`v6`, `1,747` rows + frozen `test.jsonl`): `https://huggingface.co/datasets/Rish132/bhashapolicy-multilingual-civic-qa`
  - Kaggle Dataset: `https://www.kaggle.com/datasets/rish2103/bhashapolicy-multilingual-civic-qa`
  - Kaggle Model (`4B` Edge): `https://www.kaggle.com/models/rish2103/bhashapolicy-qwen3-5-4b`
  - Kaggle Model (`9B` `<10B` Flagship): `https://www.kaggle.com/models/rish2103/bhashapolicy-qwen3-5-9b`
  - Benchmark Highlights (`test.jsonl`, 100 stratified cases across `en`, `hi`, `ta`, `bn`, `mr`): `bhashapolicy_9b` achieves **`98.00%`** Status/Refusal Accuracy vs. `77.00%` Base (`+21.0%`), **`93.33%`** Refusal Recall vs. `70.00%` Base (`+23.33%`), **`99.00%`** JSON Schema Validity vs. `80.00%` Base (`+19.0%`), and **`0.87`** Multilingual Parity; `bhashapolicy_v6` (`4B`) achieves **`77.86%`** Strict Citation F1 (`en`: **`89.29%`**).

---

## 3. LinkedIn Weekly Post Templates (Tag `@Adaption` & `@HackCulture`)

### Week 1 Post (Before Nov 28 — Forge + Invent + Visualize Loop)
- **Hook:** Why do `<10B` open models hallucinate Indian laws—and how **Adaption Visualize** caught a 26.7% schema bug before we wasted an H100 training run.
- **What I built this week on Adaption for the #AdaptiveIntelligenceChallenge:**
  - Extracted **107 pages** of official Indian statutory PDFs (`DPDP Act 2023`, `RTI Act 2005`, `Consumer Protection Act 2019`, `RBI Integrated Ombudsman Scheme 2021`) using **Adaption Forge**.
  - Generated multi-hop & adversarial out-of-scope traps with **Invent a Dataset** + strict `[Act Short Name, Section X]` citation rules via **Blueprint** + 5-language **Localize** (`en`, `hi`, `ta`, `bn`, `mr`).
  - Audited `v1` (`1,500` rows) in **Adaption Visualize**: our highlighted drill-down caught `198` missing JSON statuses + `202` drifted labels (`complete`, `resolved`, even localized `पूर्ण झाले` / `வெற்றி`)!
  - Iterated cleanly through `v2` (`0` `"other"` schema rows verified in Visualize) → `v5` (`1,692` rows, canonical Act citations, `0` eval leakage) and trained `Qwen/Qwen3.5-4B` with **AutoScientist**.
  - **Frozen 100-sample benchmark results:** Status/Refusal Accuracy **`92.00%`** (`+15%` over Base `77.00%`), JSON Validity **`94.00%`** (`+14%` over Base `80.00%`), Tamil Status Accuracy **`95.00%`** (up from `55.00%`), Multilingual Parity **`0.87`** — open-sourced on both Hugging Face (`Rish132/bhashapolicy-qwen3.5-4b`) and Kaggle (`rish2103/bhashapolicy-qwen3-5-4b`)!
- **Tags:** `@Adaption` `@HackCulture` `#AdaptiveIntelligenceChallenge` `#OpenWeights` `#MultilingualAI`

### Week 2 Post (Before Dec 5 — AutoScientist Training & Decoding Ablation)
- Share `v1 → v4 → v5` progression (`77.90% → 86.57%` section/clause F1, `77.00% → 92.00%` status accuracy), plus the `no_repeat_ngram_size=6` / `repetition_penalty=1.12` benchmark ablations.

### Week 3 Post (Before Dec 12 — Open Release & Local Edge Footprint)
- Share Hugging Face + Kaggle links (`Rish132` & `rish2103`), 4-bit RTX 5060 reproduction via `eval/benchmark.py`, and dataset release (`bhashapolicy-multilingual-civic-qa`).
