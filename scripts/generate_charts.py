"""Generate high-DPI benchmark & multilingual progression charts for BhashaPolicy documentation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_benchmark_json(path: Path) -> dict:
    """Load saved benchmark aggregate results JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def compute_section_clause_f1(gold_path: Path, preds_path: Path) -> float:
    """Compute secondary section/clause-level F1 (alias-tolerant diagnostic)."""
    import re
    from bhashapolicy.scoring import extract_citations, extract_json_payload

    gold = {r["id"]: r for r in map(json.loads, gold_path.read_text(encoding="utf-8").splitlines()) if r}
    preds = {r["id"]: r["response"] for r in map(json.loads, preds_path.read_text(encoding="utf-8").splitlines()) if r}
    sec_re = re.compile(r"(?:section|clause)\s*[0-9]+(?:\([0-9a-zA-Z]+\))*")
    f1s: list[float] = []
    for k, row in gold.items():
        if row["expected_status"] != "grounded":
            continue
        g_secs = {sec_re.search(c.lower()).group(0) for c in row["gold_citations"] if sec_re.search(c.lower())}
        resp = preds.get(k, "")
        p_cites = extract_citations(resp, extract_json_payload(resp)[0])
        p_secs = {sec_re.search(c.lower()).group(0) for c in p_cites if sec_re.search(c.lower())}
        inter = len(g_secs & p_secs)
        prec = inter / len(p_secs) if p_secs else 0.0
        rec = inter / len(g_secs) if g_secs else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    return round(sum(f1s) / len(f1s), 4) if f1s else 0.0


def render_charts(
    metrics_json: Path,
    out_dir: Path,
    gold_path: Path,
    preds_map: dict[str, Path] | None = None,
) -> list[Path]:
    """Render overall comparison, per-language heatmap/bars, and iteration progression PNGs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_benchmark_json(metrics_json)
    models = list(data.keys())
    sec_f1s = {}
    if preds_map:
        for label, p in preds_map.items():
            if label in data and p.exists():
                sec_f1s[label] = compute_section_clause_f1(gold_path, p)

    # 1. Overall Comparison Bar Chart
    metric_keys = ["status_accuracy", "json_validity_rate", "refusal_recall", "grounded_citation_f1"]
    metric_labels = ["Status/Refusal Acc", "JSON Schema Validity", "Refusal Recall", "Strict Citation F1"]
    x = np.arange(len(metric_labels))
    width = 0.8 / max(len(models), 1)
    palette = ["#64748b", "#0ea5e9", "#6366f1", "#10b981", "#f59e0b", "#0f766e"]

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=200)
    for idx, m in enumerate(models):
        vals = [data[m][k] * 100 for k in metric_keys]
        offset = (idx - (len(models) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=m, color=palette[idx % len(palette)])
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1.0,
                f"{b.get_height():.1f}%",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_title("BhashaPolicy Frozen 100-Sample Benchmark: Base vs. AutoScientist Iterations", fontsize=12, fontweight="bold", pad=42)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(len(models), 3), fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p1 = out_dir / "overall_comparison.png"
    fig.savefig(p1)
    plt.close(fig)

    # 2. Multilingual Status Acc & JSON Validity (Base vs Latest Model)
    base_key = models[0]
    best_key = models[-1]
    langs = list(data[best_key]["per_language"].keys())
    lx = np.arange(len(langs))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=200)
    for ax_i, (m_field, title) in enumerate([
        ("status_accuracy", "Status / Refusal Accuracy by Language"),
        ("json_validity_rate", "JSON Schema Validity by Language"),
    ]):
        base_vals = [data[base_key]["per_language"][lg][m_field] * 100 for lg in langs]
        best_vals = [data[best_key]["per_language"][lg][m_field] * 100 for lg in langs]
        b1 = axes[ax_i].bar(lx - 0.18, base_vals, 0.35, label=base_key, color="#94a3b8")
        b2 = axes[ax_i].bar(lx + 0.18, best_vals, 0.35, label=best_key, color="#10b981")
        for bars in (b1, b2):
            for b in bars:
                axes[ax_i].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.0f}%", ha="center", fontsize=8)
        axes[ax_i].set_ylim(0, 118)
        axes[ax_i].set_xticks(lx)
        axes[ax_i].set_xticklabels([lg.upper() for lg in langs], fontsize=10)
        axes[ax_i].set_title(title, fontsize=11, fontweight="bold", pad=26)
        axes[ax_i].grid(axis="y", linestyle="--", alpha=0.35)
        axes[ax_i].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2)
    fig.tight_layout()
    p2 = out_dir / "multilingual_breakdown.png"
    fig.savefig(p2)
    plt.close(fig)

    # 3. Iteration Trajectory Line Chart
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=200)
    mx = np.arange(len(models))
    ax.plot(mx, [data[m]["status_accuracy"] * 100 for m in models], marker="o", linewidth=2.2, label="Status/Refusal Acc", color="#10b981")
    ax.plot(mx, [data[m]["json_validity_rate"] * 100 for m in models], marker="s", linewidth=2.2, label="JSON Validity", color="#0ea5e9")
    if len(sec_f1s) == len(models):
        ax.plot(mx, [sec_f1s[m] * 100 for m in models], marker="^", linewidth=2.2, label="Section/Clause F1", color="#f59e0b")
    ax.plot(mx, [data[m]["grounded_citation_f1"] * 100 for m in models], marker="D", linewidth=1.8, linestyle="--", label="Strict Act+Section F1", color="#6366f1")
    ax.set_ylim(55, 102)
    ax.set_xticks(mx)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_title("Adaption Adaptive Data + Visualize Iterative Gain Trajectory", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    p3 = out_dir / "iteration_progression.png"
    fig.savefig(p3)
    plt.close(fig)

    return [p1, p2, p3]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate BhashaPolicy PNG benchmark charts")
    parser.add_argument("--metrics-json", type=Path, default=ROOT_DIR / "artifacts" / "benchmark_final.json")
    parser.add_argument("--gold", type=Path, default=ROOT_DIR / "data" / "eval_frozen" / "test.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "docs" / "assets" / "benchmarks")
    args = parser.parse_args()

    preds_map = {
        "base_qwen3.5_4b": ROOT_DIR / "artifacts" / "preds_base_100.jsonl",
        "bhashapolicy_v1_1024": ROOT_DIR / "artifacts" / "preds_v1_1024.jsonl",
        "bhashapolicy_v4": ROOT_DIR / "artifacts" / "preds_v4.jsonl",
        "bhashapolicy_v5": ROOT_DIR / "artifacts" / "preds_v5.jsonl",
        "bhashapolicy_v6": ROOT_DIR / "artifacts" / "preds_v6.jsonl",
        "bhashapolicy_9b": ROOT_DIR / "artifacts" / "preds_9b.jsonl",
    }
    paths = render_charts(args.metrics_json, args.out_dir, args.gold, preds_map=preds_map)
    for p in paths:
        print(f"Generated chart: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
