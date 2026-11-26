# Data Pipeline: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Draft v0.1 · Last updated: 2026-11-25
> Related: [Project Brief](../00-overview/PROJECT_BRIEF.md) · [Models](MODELS.md) · [Prompts](PROMPTS.md) · [AI Evals](AI_EVALS.md)

---

## 1. End-to-End Pipeline Diagram

```mermaid
flowchart TD
    S[Official Statutory PDFs in data/raw/] --> P1[Local Partition: Hold Out 20% Sections/Queries]
    P1 --> E[Frozen Eval Split: data/eval_frozen/test.jsonl]
    P1 --> T[Train Source Docs]
    T --> F[Adaption Forge: upload_file + launch_preprocessing]
    I[Adversarial Refusal & Multi-Hop Specs] --> INV[Adaption Invent a Dataset]
    F --> C[Adaption Combine + Recipes<br/>deduplication + reasoning_traces + hallucination_mitigation]
    INV --> C
    C --> BP[Adaption Blueprint<br/>Citation Brackets + Refusal Policy + JSON Schema]
    BP --> LOC[Adaption Expand + Localize<br/>en, hi, ta, bn, mr + ~35% General Diversity]
    LOC --> VIZ[Web UI: Diagnosis & Visualize Audit]
    VIZ -->|Row-level fixes| BP
    VIZ -->|v2 Clean Dataset >= 1,000 rows| AS[AutoScientist Training]
```

---

## 2. Primary Source Corpus (`E-01`)

All sources are official public government/regulatory documents (no scraped private PII):
1. **Digital Personal Data Protection Act, 2023 (India)** — data principal rights, consent, grievance redressal, penalties.
2. **Consumer Protection Act, 2019 & E-Commerce Rules** — consumer rights, unfair trade practices, jurisdiction, refund timelines.
3. **Reserve Bank of India — Integrated Ombudsman Scheme, 2021** — UPI/digital payment complaints, escalation SLAs, award limits.
4. **Right to Information (RTI) Act, 2005** — public authority obligations, 30-day / 48-hour life-and-liberty timelines, Section 8 exemptions.

> [!IMPORTANT]
> **Zero Contamination Rule (`R-02`):** Before running any Adaption upload, specific statutory subsections and handcrafted multilingual test cases are written into `data/eval_frozen/test.jsonl` and never included in `Forge` / `Invent` training uploads.

---

## 3. Adaption Stage Configurations (`F-01`–`F-05`)

1. **Forge (`per_page`):**
   - Extracts all `107` pages from the 4 official Indian statutory PDFs (`dpdp_act_2023.pdf`, `rti_act_2005.pdf`, `rbi_integrated_ombudsman_2021.pdf`, `consumer_protection_act_2019.pdf`) at `1` credit/page (`107` credits).
   - After preprocessing completes, inspect the exact extracted column name on the Mapping step in the Web UI and map it into `datasets.adapt` (`completion` or `context` + `universal_prompt` per Adaption runbooks).
2. **Invent a Dataset (`F-02`):**
   - Generates `500` targeted rows covering single-section grounded QA, multi-hop escalation scenarios, and **unanswerable / out-of-scope adversarial questions** paired with deterministic `"status": "refused"` outputs (`150` credits including 4-language localization).
3. **Recipes (`F-03`):**
   - `deduplication`: `True`
   - `prompt_rephrase`: `True` (with `length="detailed"` for rich queries)
   - `reasoning_traces`: `True` (critical for `Qwen/Qwen3.5-4B` step-by-step statutory verification)
   - `hallucination_mitigation`: `True`
4. **Blueprint (`F-03`):**
   - Exact global system specification defined in [Prompts](PROMPTS.md).
5. **Expand & Localize (`F-04`) + Combine (`datasets.combine`):**
   - Target languages: `en` (English), `hi` (Hindi), `ta` (Tamil), `bn` (Bengali), `mr` (Marathi).
   - Expand Forge+Adapted dataset (`similar_rows` + `domain_rows` + ~35% `general_rows` diversity mix) and merge with the `Invent` dataset via `datasets.combine.validate` + `datasets.combine.create` to reach **1,500–2,000+ effective rows** before AutoScientist.

---

## 4. Mandatory `Visualize` Audit Loop (`F-05`)

After `v1` dataset creation on Adaption:
1. Open the dataset in `adaptionlabs.ai/app` → **Visualize**.
2. Run four required plain-language queries:
   - *"Compare completion lengths and quality across target languages (`en`, `hi`, `ta`, `bn`, `mr`)."*
   - *"Which prompts or languages are missing `[Act, Section]` citation brackets?"*
   - *"Show the distribution of grounded answers vs. refusal answers by domain."*
   - *"Find rows where reasoning traces contradict or omit the cited section."*
3. Click anomalous bars to inspect exact row IDs, export screenshots to `docs/assets/visualize/`, log findings in `E-04` (`VisualizeInsight`), and run `v2` refinement before launching AutoScientist.

---

## 5. Executed Dataset Iterations (`v1` → `v5`)

| Version | Adaption Dataset ID | Rows | Key Transform / Audit Fix |
|---|---|---:|---|
| `forge` + `adapt` | `dcd3e2b4-c9f4-4f4a-a81e-80443cf490c8` | 1,431 | `107` PDF pages extracted; `386` clean `similar` Q&A kept after auditing off-domain/questionless pools |
| `v1` (`Invent`) | `67e6c86a-bf6d-4e46-8202-d61ffee587d5` | 1,500 | Audited in Visualize (`b9e9d8a1...`); surfaced `400` (`26.7%`) `"other"`/missing JSON statuses |
| `v2` | `28e1b16b-9682-4c22-853f-c32a0464003e` | 1,953 | Schema repair via `clean_invent_v2.py` + `build_master_v2.py`; Visualize `v2` (`e34d9dd0...`) verified `0` `"other"` rows |
| `v3` | `6e5fe285-8ec5-4284-b1cb-d2a64416f1ff` | 1,662 | Dropped `326` questionless `forge_pdf` summaries via `build_master_v3.py` + added `35` `<statutory_context>` anchors |
| `v4` | `c6b95be8-05e5-4a5b-95f5-39ca0e94b1e7` | 1,662 | Condensed prose (`<=1,350` chars, avg `1,832.4` chars) via `build_master_v4.py` |
| `v5` | `917a1354-6ad5-46f0-90b7-182bced112f1` | 1,692 | Eliminated remaining `CPA` (`0`) & `RBI Ombudsman Scheme 2021` aliases + added `30` compliance-bypass/Consumer/RBI anchors (`1,476` grounded, `216` refused, `0` eval leakage) |
| **`v6` (Released)** | `6fa1b7cc-08aa-42de-bdbf-724ddf78c027` | 1,747 | Added `55` disjoint `<statutory_context>` anchors across all 4 Indian Acts + fenced-JSON refusal hardening via `build_master_v6.py` (`1,511` grounded, `236` refused, `0` eval leakage) |
