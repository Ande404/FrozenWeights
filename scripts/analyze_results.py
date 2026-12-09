"""Checkpoint 3 analysis: significance tests, error analysis and figures from a results folder.

Reads the per-run JSON files and Swahili test predictions written by run_experiments.py and writes,
into <results-dir>/analysis/:

  bootstrap.csv            paired bootstrap for method pairs and few-shot gains (all 3 seeds pooled)
  error_kinds.csv          missed / spurious / wrong type / wrong boundary, per method and setting
  org_false_positives.csv  why predicted ORG entities are wrong, per method and setting
  spurious_org_strings.csv most frequent spurious ORG strings, zero-shot vs. +1,000
  per_type.csv             Swahili P/R/F1 overall and per type, and English test F1 (mean and std over seeds)
  name_recall.csv          PER recall on Swahili names seen / partly seen / unseen as PER in English training
  fig_f1_vs_swahili_data.png, fig_f1_vs_cost.png

Usage:  python scripts/analyze_results.py --results-dir results/checkpoint3
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from seqeval.scheme import IOB2, Entities

METHODS = ["full_ft", "lora", "qlora", "adapters", "head_only"]
NAMES = {"full_ft": "Full fine-tuning", "lora": "LoRA", "qlora": "QLoRA", "adapters": "Adapters",
         "head_only": "Head only"}
SETTINGS = ["zs", "fs100", "fs1000"]
SW_SENTENCES = {"zs": 0, "fs100": 100, "fs1000": 1000}
SEEDS = [1, 2, 3]
# fixed categorical order (dataviz reference palette, slots 1-5), plus a marker per method
COLORS = {"full_ft": "#2a78d6", "lora": "#eb6834", "qlora": "#1baf7a", "adapters": "#eda100",
          "head_only": "#e87ba4"}
MARKERS = {"full_ft": "o", "lora": "s", "qlora": "D", "adapters": "^", "head_only": "v"}


def run_name(method, setting, seed):
    """File name stem used by scripts/run_experiments.py for a final run."""
    return f"{method}_seed{seed}" if setting == "zs" else f"{method}_{setting}_seed{seed}"


def load_preds(results, method, setting, seed):
    """Prediction rows, each with strict IOB2 entities (type, start, end inclusive) for gold and pred,
    extracted exactly as seqeval's strict mode does for the reported scores."""
    path = results / f"{run_name(method, setting, seed)}_sw_test_predictions.jsonl"
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for key, out in (("gold", "g_ents"), ("pred", "p_ents")):
        for r, ents in zip(rows, Entities([r[key] for r in rows], IOB2).entities):
            r[out] = [(e.tag, e.start, e.end - 1) for e in ents]
    return rows


def load_run(results, method, setting, seed):
    """The per-run JSON record (config, cost and metrics)."""
    return json.loads((results / f"{run_name(method, setting, seed)}.json").read_text())


# ----------------------------------------------------------------------------- bootstrap

def sentence_counts(rows):
    """Per-sentence true positives, predicted and gold entity counts (strict span + type)."""
    tp, n_pred, n_gold = [], [], []
    for r in rows:
        g, p = set(r["g_ents"]), set(r["p_ents"])
        tp.append(len(g & p)); n_pred.append(len(p)); n_gold.append(len(g))
    return np.array(tp), np.array(n_pred), np.array(n_gold)


def f1_of(counts, idx):
    """Micro F1 over the sentences in idx (one row of indices per bootstrap resample)."""
    # F1 = 2TP / (predicted + gold); max(..., 1) avoids dividing by zero on an empty sample.
    tp, n_pred, n_gold = (c[idx].sum(-1) for c in counts)
    return 2 * tp / np.maximum(n_pred + n_gold, 1)


def pooled_bootstrap(counts_a, counts_b, n_resamples=1000, seed=0):
    """Paired bootstrap over test sentences, pooling seeds: each round draws one set of sentences,
    scores every seed's run of A and B on it, and compares the seed-mean F1 of A and B."""
    n = len(counts_a[0][0])
    idx = np.random.default_rng(seed).integers(0, n, (n_resamples, n))
    full = np.arange(n)[None, :]
    mean = lambda cs, ix: np.mean([f1_of(c, ix) for c in cs], axis=0)
    deltas = 100 * (mean(counts_a, idx) - mean(counts_b, idx))
    delta = float(100 * (mean(counts_a, full) - mean(counts_b, full))[0])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = float(min((deltas <= 0).mean(), (deltas >= 0).mean()) * 2)  # two-sided
    return delta, float(lo), float(hi), max(p, 1 / n_resamples)


# ----------------------------------------------------------------------------- error analysis

def overlaps(a, b):
    """True if two entities (type, start, end) share at least one word."""
    return a[1] <= b[2] and b[1] <= a[2]


def classify_errors(rows):
    """Each wrong entity gets one kind (as in the Checkpoint 2 memo):
    missed = gold entity with no overlapping prediction; spurious = prediction with no overlapping
    gold entity; wrong type = same span, other type; wrong boundary = overlapping span, other edges."""
    kinds = Counter()
    for r in rows:
        gold, pred = r["g_ents"], r["p_ents"]
        gs, ps = set(gold), set(pred)
        for p in pred:
            if p in gs:
                continue
            if any((g[1], g[2]) == (p[1], p[2]) for g in gold):
                kinds["wrong type", p[0]] += 1
            elif any(overlaps(p, g) for g in gold):
                kinds["wrong boundary", p[0]] += 1
            else:
                kinds["spurious", p[0]] += 1
        for g in gold:
            if g not in ps and not any(overlaps(g, p) for p in pred):
                kinds["missed", g[0]] += 1
    return kinds


def org_false_positives(rows):
    """Why a predicted ORG is wrong (the Checkpoint 1 Table 3 breakdown) and which strings are spurious."""
    kinds, strings = Counter(), Counter()
    for r in rows:
        gold, pred = r["g_ents"], set(r["p_ents"])
        for p in pred:
            if p[0] != "ORG" or p in set(gold):
                continue
            ov = [g for g in gold if overlaps(p, g)]
            if not ov:
                kinds["untagged span"] += 1
                strings[" ".join(r["tokens"][p[1]:p[2] + 1])] += 1
            elif any(g[0] == "ORG" for g in ov):
                kinds["ORG, wrong boundary"] += 1
            elif any(g[0] == "LOC" for g in ov):
                kinds["gold LOC"] += 1
            else:
                kinds["gold PER"] += 1
    return kinds, strings


def english_person_names(path):
    """Full strings and single tokens of every PER entity in the English training data."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    strings, tokens = set(), set()
    for r, ents in zip(rows, Entities([r["tags"] for r in rows], IOB2).entities):
        for e in ents:
            if e.tag == "PER":
                words = r["tokens"][e.start:e.end]
                strings.add(" ".join(words)); tokens.update(words)
    return strings, tokens


def name_recall(rows, en_strings, en_tokens):
    """Strict PER recall split by whether the gold name was seen in English training: the whole name
    ('seen'), only some of its words ('partly seen', e.g. a shared first name) or none of it ('unseen')."""
    hits, total = Counter(), Counter()
    for r in rows:
        pred = set(r["p_ents"])
        for g in r["g_ents"]:
            if g[0] != "PER":
                continue
            words = r["tokens"][g[1]:g[2] + 1]
            group = ("seen" if " ".join(words) in en_strings
                     else "partly seen" if any(w in en_tokens for w in words) else "unseen")
            total[group] += 1
            hits[group] += g in pred
    return hits, total


# ----------------------------------------------------------------------------- figures

def figures(results, out, runs):
    """Draw the two result figures used in the report and save them as PNG files in `out`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.labelcolor": "#333333",
                         "xtick.color": "#555555", "ytick.color": "#555555", "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})

    def f1s(m, s):
        return np.array([100 * runs[m, s, k]["metrics"]["sw_test"]["f1"] for k in SEEDS])

    # Figure 1: F1 against Swahili training sentences, and the gap to full fine-tuning
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(SETTINGS))
    for m in METHODS:
        v = [f1s(m, s) for s in SETTINGS]
        a.errorbar(x, [i.mean() for i in v], yerr=[i.std(ddof=1) for i in v], color=COLORS[m],
                   marker=MARKERS[m], ms=5, lw=1.8, capsize=2, label=NAMES[m])
    a.set_xticks(x, ["0 (zero-shot)", "100", "1,000"])
    a.set_xlabel("Labelled Swahili sentences added to training")
    a.set_ylabel("Swahili test F1")
    a.set_title("(a) Swahili F1 by amount of Swahili data", fontsize=9, loc="left")
    a.legend(fontsize=7.5, loc="center right", bbox_to_anchor=(1.0, 0.42))
    width = 0.24
    for i, m in enumerate(["lora", "qlora", "adapters"]):
        gaps = [f1s(m, s) - f1s("full_ft", s) for s in SETTINGS]
        b.bar(x + (i - 1) * width, [g.mean() for g in gaps], width * 0.9, yerr=[g.std(ddof=1) for g in gaps],
              color=COLORS[m], capsize=2, label=NAMES[m], error_kw={"elinewidth": 0.8, "ecolor": "#444444"})
    b.axhline(0, color="#555555", lw=0.8)
    b.set_xticks(x, ["0", "100", "1,000"])
    b.set_xlabel("Labelled Swahili sentences added to training")
    b.set_ylabel("F1 minus full fine-tuning (points)")
    b.set_title("(b) Gap to full fine-tuning", fontsize=9, loc="left")
    b.legend(fontsize=7.5, loc="upper right")
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig_f1_vs_swahili_data.png", dpi=220)
    plt.close(fig)

    # Figure 2: F1 against cost (zero-shot and +1,000), peak memory and saved weights
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, key, label, log in ((axes[0], "peak_memory_gb", "Peak GPU memory during training (GB)", False),
                                (axes[1], "checkpoint_mb", "Saved per task (MB, log scale)", True)):
        for m in METHODS:
            c = runs[m, "zs", 1]["cost"][key]
            c = max(c, 0.021) if key == "checkpoint_mb" else c
            for s, fill in (("zs", True), ("fs1000", False)):
                v = f1s(m, s)
                ax.errorbar(c, v.mean(), yerr=v.std(ddof=1), marker=MARKERS[m], ms=6, color=COLORS[m],
                            mfc=COLORS[m] if fill else "white", capsize=2, lw=0,
                            elinewidth=0.8, label=NAMES[m] if s == "zs" else None)
            ax.plot([c, c], [f1s(m, "zs").mean(), f1s(m, "fs1000").mean()], color=COLORS[m], lw=0.8, ls=":")
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("Swahili test F1")
    axes[0].set_title("(a) F1 vs. memory", fontsize=9, loc="left")
    axes[1].set_title("(b) F1 vs. storage per task", fontsize=9, loc="left")
    axes[1].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_f1_vs_cost.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def write_csv(path, header, rows):
    """Write one analysis table as CSV."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    """Load all 45 final runs and write every analysis table and figure to <results-dir>/analysis/."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/checkpoint3")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--english-train", default="data/processed/en/train.jsonl",
                    help="for the seen/unseen name split (run scripts/download_data.py first)")
    args = ap.parse_args()
    results = Path(args.results_dir)
    out = results / "analysis"
    out.mkdir(exist_ok=True)

    # Everything is keyed by (method, setting, seed); all 45 runs must be present.
    runs = {(m, s, k): load_run(results, m, s, k) for m in METHODS for s in SETTINGS for k in SEEDS}
    preds = {(m, s, k): load_preds(results, m, s, k) for m in METHODS for s in SETTINGS for k in SEEDS}
    counts = {key: sentence_counts(rows) for key, rows in preds.items()}

    # significance
    pairs = [("full_ft", "lora"), ("full_ft", "qlora"), ("full_ft", "adapters"), ("lora", "qlora"),
             ("lora", "adapters"), ("qlora", "adapters"), ("lora", "head_only")]
    rows = []
    for s in SETTINGS:
        for a, b in pairs:
            d, lo, hi, p = pooled_bootstrap([counts[a, s, k] for k in SEEDS], [counts[b, s, k] for k in SEEDS],
                                            args.resamples)
            rows.append([s, f"{a} - {b}", f"{d:.2f}", f"{lo:.2f}", f"{hi:.2f}", f"{p:.3f}"])
    for m in METHODS:
        for s in ("fs100", "fs1000"):
            d, lo, hi, p = pooled_bootstrap([counts[m, s, k] for k in SEEDS], [counts[m, "zs", k] for k in SEEDS],
                                            args.resamples)
            rows.append([f"{s} vs zs", m, f"{d:.2f}", f"{lo:.2f}", f"{hi:.2f}", f"{p:.3f}"])
    write_csv(out / "bootstrap.csv", ["setting", "comparison (A - B)", "delta F1", "ci95 low", "ci95 high",
                                      "p (two-sided)"], rows)

    # error kinds (mean over seeds)
    rows = []
    for m in METHODS:
        for s in SETTINGS:
            total = Counter()
            for k in SEEDS:
                total.update(classify_errors(preds[m, s, k]))
            for kind in ("missed", "spurious", "wrong type", "wrong boundary"):
                per = [total[kind, t] / len(SEEDS) for t in ("PER", "ORG", "LOC")]
                rows.append([m, s, kind, *(f"{v:.0f}" for v in per), f"{sum(per):.0f}"])
    write_csv(out / "error_kinds.csv", ["method", "setting", "kind", "PER", "ORG", "LOC", "total"], rows)

    # ORG false positives and spurious ORG strings
    rows, strings = [], {}
    for m in METHODS:
        for s in SETTINGS:
            kinds, strs = Counter(), Counter()
            for k in SEEDS:
                a, b = org_false_positives(preds[m, s, k])
                kinds.update(a); strs.update(b)
            strings[m, s] = strs
            tot = sum(kinds.values())
            rows.append([m, s, *(f"{kinds[c] / 3:.0f}" for c in ("untagged span", "ORG, wrong boundary",
                                                                 "gold LOC", "gold PER")), f"{tot / 3:.0f}"])
    write_csv(out / "org_false_positives.csv",
              ["method", "setting", "untagged span", "ORG wrong boundary", "gold LOC", "gold PER", "total"], rows)
    rows = []
    for m in ("full_ft", "lora"):
        # ties broken alphabetically so the file is identical on every run
        for text, n in sorted(strings[m, "zs"].items(), key=lambda kv: (-kv[1], kv[0]))[:25]:
            rows.append([m, text, f"{n / 3:.1f}", f"{strings[m, 'fs100'][text] / 3:.1f}",
                         f"{strings[m, 'fs1000'][text] / 3:.1f}"])
    write_csv(out / "spurious_org_strings.csv", ["method", "span", "zs (per run)", "fs100", "fs1000"], rows)

    # per-type scores and English test F1 (mean and sample std over seeds, in points)
    cols = [("sw_test", k) for k in ("precision", "recall", "f1", "PER_f1", "ORG_f1", "LOC_f1",
                                     "ORG_precision", "ORG_recall")] + [("en_test", "f1")]
    rows = []
    for m in METHODS:
        for s in SETTINGS:
            cells = []
            for split, k in cols:
                v = np.array([100 * runs[m, s, seed]["metrics"][split][k] for seed in SEEDS])
                cells += [f"{v.mean():.2f}", f"{v.std(ddof=1):.2f}"]
            rows.append([m, s, *cells])
    write_csv(out / "per_type.csv", ["method", "setting",
                                     *(f"{split}_{k}_{stat}" for split, k in cols for stat in ("mean", "std"))], rows)

    # PER recall on names seen vs. unseen in English training (seeds pooled)
    en_strings, en_tokens = english_person_names(Path(args.english_train))
    rows = []
    for m in METHODS:
        for s in SETTINGS:
            hits, total = Counter(), Counter()
            for k in SEEDS:
                h, t = name_recall(preds[m, s, k], en_strings, en_tokens)
                hits.update(h); total.update(t)
            for g in ("seen", "partly seen", "unseen"):
                rows.append([m, s, g, total[g] // len(SEEDS), f"{100 * hits[g] / max(total[g], 1):.1f}"])
    write_csv(out / "name_recall.csv", ["method", "setting", "name group", "gold PER entities", "recall"], rows)

    figures(results, out, runs)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
