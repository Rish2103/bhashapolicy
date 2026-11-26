# Visualize Diagnostic Audit (`E-04`): BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Completed v1 Audit · Last updated: 2026-11-25
> Related: [Data Pipeline](DATA_PIPELINE.md) · [Prompts](PROMPTS.md) · [AI Evals](AI_EVALS.md)

---

## 1. Adaption Visualize Session

- **Dataset Audited:** `bhashapolicy-v1-invent` (`67e6c86a-bf6d-4e46-8202-d61ffee587d5`, `1,500` rows)
- **Measure Tab Baseline:** Quality Score `8.5` · Grade `B` · Domain Percentile `19.2` · Diversity Score `0.36` · Avg Prompt `72` words · Avg Completion `414` words · Domain `Legal (100%) — Administrative Law, Consumer Law (India)`
- **Visualize Session URL:** `https://adaptionlabs.ai/app/chat/visualize/b9e9d8a1-a04f-42bd-b93c-9cc8bcb9faf3`
- **Artifacts / Recording:** [recording.mp4](file:///C:/Users/RISHABH/.gemini/antigravity/brain/d4bf560c-5cc7-4475-925d-7fb2223d5ec5/recording.mp4)

---

## 2. Plain-Language Queries & Row-Level Findings

### Query 1 — Language Balance & Verbosity Parity
- **Prompt:** *"Show the row distribution by target_language_code and compare average completion length across languages."*
- **Chart:** Dual-panel bar chart (*"Rows and average completion length by language"*)
- **Exact Results:**
  - `original` (English): `500` rows · avg `2,929.72` chars
  - `hi-Deva-IN` (Hindi): `251` rows · avg `2,799.55` chars
  - `bn-Beng-IN` (Bangla): `250` rows · avg `2,718.99` chars
  - `ta-Taml-IN` (Tamil): `250` rows · avg `3,212.37` chars *(highlighted slice: ~493 chars longer than Bangla)*
  - `mr-Deva-IN` (Marathi): `249` rows · avg `2,805.76` chars
- **Insight:** Balanced 5-language coverage (`2:1:1:1:1` EN vs Indic split), confirming no under-represented regional language.

![v1 Rows and Average Completion Length by Language](../assets/visualize/v1_language_balance.png)

### Query 2 & 3 — JSON Schema Drift & Highlighted Drill-Down
- **Query 2:** *"Show the distribution of JSON status values (success, refused, resolved, or other) in enhanced_completion across the dataset."*
  - `success`: **776** (`51.7%`)
  - `other`: **400** (`26.7%`)
  - `refused`: **168** (`11.2%`)
  - `resolved`: **156** (`10.4%`)
- **Highlighted Drill-Down (`other` bar → Query 3):** *"Which status values make up the 400 other completions?"*
  - `No status extracted` (missing JSON key): **198** (`49.5%` of Other)
  - Non-canonical enum drift: `complete` (`106`), `completed` (`61`), `answered` (`16`), `fulfilled` (`12`), `refused_partial` (`4`), `refused_partial_advice` (`1`), localized `पूर्ण झाले` (`1`), `வெற்றி` (`1`).

![v1 Completion Status Distribution Showing 26.7% Other Drift](../assets/visualize/v1_status_distribution.png)
![v1 Highlighted Drill-Down of 400 Other Completions](../assets/visualize/v1_other_status_drilldown.png)

---

## 3. Concrete `v2` Fixes Applied (`scripts/clean_invent_v2.py`)

Based directly on Visualize Queries 2 & 3 (`1,500` input rows → **`1,241`** validated `v2` rows):
1. Dropped `242` rows missing JSON fences, `16` rows with invalid JSON, and `1` off-domain whimsical persona wrapper surfaced during inspection.
2. Canonicalized all `status` enum values strictly to `"grounded"` (`1,083` rows) vs. `"refused"` (`158` rows) and all `language` tags strictly to `"en"` (`470`), `"mr"` (`208`), `"ta"` (`200`), `"hi"` (`194`), and `"bn"` (`169`).
3. Cleared `citations` and `next_steps` on `"refused"` rows and validated `100%` of remaining rows against `PolicyResponseJSON` (`src/bhashapolicy/scoring.py`) with `0` leakage against `data/eval_frozen/test.jsonl` (`data/interim/invent_v2_cleaned.jsonl`).
4. Merged with `712` filtered Forge PDF-grounded rows (`scripts/build_master_v2.py`) into `bhashapolicy-v2-master` (`28e1b16b-9682-4c22-853f-c32a0464003e`, `1,953` rows).

---

## 4. `v2` Verification in Adaption `Visualize` (Before vs. After Proof)

- **Visualize `v2` Session URL:** `https://adaptionlabs.ai/app/chat/visualize/e34d9dd0-cd1d-40db-a594-b8d6c5da4b11`
- **Completion Status Distribution (All `1,953` Rows):**
  - `grounded`: **`1,714`** (`87.8%`)
  - `refused`: **`239`** (`12.2%`)
  - `other / missing JSON`: **`0`** (`0.0%` — down from `400` / `26.7%` in `v1`!)
- **Script & Length Consistency (`1,953` Rows):**
  - Latin (`en`): `960` rows · avg `2,918` chars
  - Devanagari (`hi` + `mr`): `513` rows · avg `2,894.3` chars
  - Tamil (`ta`): `255` rows · avg `3,280.3` chars
  - Bengali (`bn`): `225` rows · avg `2,896.8` chars

![v2 Row Distribution by Language](../assets/visualize/v2_language_rows.png)
![v2 Average Completion Length by Language](../assets/visualize/v2_completion_lengths.png)
![v2 Verified Completion Status Distribution (0% Other)](../assets/visualize/v2_verified_status_zero_drift.png)

---

## 5. Downstream Iterative Audits (`v3 → v4 → v5`)

- **`v3` (`scripts/build_master_v3.py`, dataset `6e5fe285-8ec5-4284-b1cb-d2a64416f1ff`, `1,662` rows):** Dropped questionless `forge_pdf` summary rows (`326` rows, including `119` literally stating `"no specific question"`) and `696` off-topic domain rows; added `35` `<statutory_context>` anchors across `en`, `hi`, `ta`, `bn`, `mr`.
- **`v4` (`scripts/build_master_v4.py`, dataset `c6b95be8-05e5-4a5b-95f5-39ca0e94b1e7`, `1,662` rows):** Condensed verbose prose (`<=1,350` chars, reducing avg completion length to `1,832.4` chars) to eliminate `512`-token mid-JSON truncation; post-eval inspection surfaced `249` remaining `CPA` abbreviations, `25` `CPA 2019` occurrences inside `next_steps`, and `103` `RBI Ombudsman Scheme 2021` variants missing `"Integrated"`.
- **`v5` (`scripts/build_master_v5.py`, dataset `917a1354-6ad5-46f0-90b7-182bced112f1`, `1,692` rows):** Eliminated all `CPA` (`0` remaining) and `RBI Ombudsman Scheme 2021` citation aliases across prose, JSON `citations`, and `next_steps`; added `30` disjoint `<statutory_context>` anchors yielding `1,476` grounded + `216` refused rows with `0` eval leakage.
- **`v6` (`scripts/build_master_v6.py`, dataset `6fa1b7cc-08aa-42de-bdbf-724ddf78c027`, `1,747` rows):** Added `55` disjoint `<statutory_context>` grounding and fenced-JSON refusal anchors across all 4 Indian Acts and 5 languages (`1,511` grounded, `236` refused, `hi: 218`, `ta: 224`, `en: 880`, `mr: 232`, `bn: 193`, `0` eval leakage). Used to train both `bhashapolicy_v6` (`4B`, `77.86%` Strict Citation F1) and `bhashapolicy_9b` (`9B`, `98.00%` Status Acc / `99.00%` JSON Validity).
