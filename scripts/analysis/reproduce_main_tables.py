#!/usr/bin/env python3
"""
Reproduce the main tables of the FlakyAdvisor paper from the released predictions.

Inputs (no GPU, no API calls):
  --predictions  data/flakylens_predictions.csv   (FlakyLens Tier-1 output for all 8,574 tests)
  --llm-dir      data/llm_outputs                 (30 files <llm>__<zs|fs>__run<r>.jsonl)
Outputs (in --out):
  table2_standalone.csv, table3_r1_and_voting.csv, table5_leave_one_llm_out.csv,
  table5_no_unique_winner.csv, table6_flakylens_confusion.csv, table8_consensus_levels.csv,
  rq5_label_stability.csv, mcnemar_tests.csv, main_tables.md

The remaining tables and figures (project-level inference, LOFO model selection, baselines,
per-class metrics, error capture, error correlation) are produced by
scripts/analysis/extended_analysis.py.
"""
import argparse
import glob
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

CATS = ["Async Wait", "Concurrency", "Time", "UC", "TOD"]  # the five flaky categories
NF = "Non-flaky"
LLMS = ["claude", "deepseek", "gemini", "llama", "openai"]  # alphabetical order (used for ties)
MODES = ["zs", "fs"]
RUNS = [1, 2, 3]
MODE_NAME = {"zs": "zero-shot", "fs": "few-shot"}


# --------------------------------------------------------------------------- data
def load(pred_path, llm_dir):
    allr = pd.read_csv(pred_path)
    fl = allr[allr["scope"] == "flaky"].reset_index(drop=True)
    keys = (fl.fold.astype(int).astype(str) + "|" + fl.project.astype(str) + "|" + fl.test_name.astype(str)).tolist()
    assert len(fl) == 280 and len(set(keys)) == 280, "expected 280 unique flaky tests"
    y = fl.true_cat.to_numpy()
    f = fl.top1.to_numpy()
    preds = {}
    for llm in LLMS:
        for mode in MODES:
            for run in RUNS:
                p = os.path.join(llm_dir, f"{llm}__{mode}__run{run}.jsonl")
                recs = {}
                with open(p, encoding="utf-8") as fh:
                    for line in fh:
                        r = json.loads(line)
                        recs[r["key"]] = r["ranking"][0] if r.get("parse_ok") and r["ranking"] else None
                missing = [k for k in keys if k not in recs]
                if missing:
                    sys.exit(f"{p}: {len(missing)} keys missing")
                preds[(llm, mode, run)] = np.array([recs[k] for k in keys], dtype=object)
    return allr, fl, y, f, preds


def acc(pred, y):
    return 100.0 * np.mean(pred == y)


def mcnemar(a_correct, b_correct):
    """Exact McNemar test (two-sided binomial test on discordant pairs)."""
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    return 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue


def msd(vals):
    vals = np.asarray(vals, float)
    return vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0)


def fmt(vals, d=1):
    m, s = msd(vals)
    return f"{m:.{d}f} ± {s:.{d}f}"


def prange(ps):
    def one(p):
        return "<0.0001" if p < 0.0001 else f"{p:.4f}"
    lo, hi = min(ps), max(ps)
    return one(lo) if one(lo) == one(hi) else f"{one(lo)}–{one(hi)}"


# --------------------------------------------------------------------------- rules
def votes(labels_by_llm, i):
    v = {c: 0 for c in CATS}
    for lab in labels_by_llm:
        if lab[i] in v:
            v[lab[i]] += 1
    return v


def r1(f, labels_by_llm, k, unique=True, order=None):
    """R1(k): replace f with the unique highest-voted flaky category c* if V(c*) >= k and c* != f.
    With unique=False, ties for the highest count are broken by the first LLM in `order`
    (alphabetical) whose vote is among the tied categories."""
    out = f.copy()
    for i in range(len(f)):
        v = votes(labels_by_llm, i)
        top = max(v.values())
        if top == 0 or top < k:
            continue
        winners = [c for c in CATS if v[c] == top]
        if len(winners) == 1:
            c = winners[0]
        elif unique:
            continue
        else:
            c = next(lab[i] for lab in (order or labels_by_llm) if lab[i] in winners)
        if c != f[i]:
            out[i] = c
    return out


def pure_vote(labels_by_llm, llm_acc):
    """Plurality over all six labels of the LLMs; ties go to the label of the most accurate LLM
    (standalone accuracy in the same run and mode) among the tied labels."""
    rank = sorted(range(len(labels_by_llm)), key=lambda j: -llm_acc[j])
    out = np.empty(len(labels_by_llm[0]), dtype=object)
    for i in range(len(out)):
        cnt = {}
        for lab in labels_by_llm:
            if lab[i] is not None:
                cnt[lab[i]] = cnt.get(lab[i], 0) + 1
        top = max(cnt.values())
        winners = {c for c, n in cnt.items() if n == top}
        out[i] = next(labels_by_llm[j][i] for j in rank if labels_by_llm[j][i] in winners)
    return out


def llm_fl_vote(f, labels_by_llm):
    """FlakyLens as a sixth voter, Non-flaky votes ignored, FlakyLens label kept on ties."""
    out = f.copy()
    for i in range(len(f)):
        v = votes(labels_by_llm, i)
        v[f[i]] += 1
        top = max(v.values())
        winners = [c for c in CATS if v[c] == top]
        out[i] = winners[0] if len(winners) == 1 else f[i]
    return out


def consensus_level(a):
    return "HIGH" if a >= 4 else ("MEDIUM" if a >= 2 else "LOW")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default="data/flakylens_predictions.csv")
    ap.add_argument("--llm-dir", default="data/llm_outputs")
    ap.add_argument("--out", default="results/main_tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    allr, fl, y, f, P = load(a.predictions, a.llm_dir)
    fl_correct = f == y
    md = ["# FlakyAdvisor – main tables reproduced from released predictions", ""]
    tests = []

    # ---------------- FlakyLens gate and baseline (Section V-A)
    nf = allr[allr.scope != "flaky"]
    fp = int(nf.flaky_pred.sum())
    tp = int(fl.flaky_pred.sum())
    top3 = fl.top3.astype(str).str.split("|")
    top3_hit = np.array([y[i] in top3[i] for i in range(len(y))])
    ranks = [(top3[i].index(y[i]) + 1) if y[i] in top3[i] else None for i in range(len(y))]
    mrr3 = np.mean([1.0 / r if r else 0.0 for r in ranks])
    md += ["## FlakyLens baseline (Section V-A)", "",
           f"- Flaky tests detected: {tp}/280; false positives: {fp}/{len(nf)}; precision {100 * tp / (tp + fp):.2f}%",
           f"- Top-1 accuracy {acc(f, y):.1f}%, top-3 accuracy {100 * top3_hit.mean():.1f}%, MRR@3 {mrr3:.3f}",
           f"- Top-1 predictions with confidence > 0.99: {100 * np.mean(fl.top1_prob > 0.99):.1f}% "
           f"(incorrect ones: {int(np.sum((fl.top1_prob > 0.99) & ~fl_correct))}/{int(np.sum(~fl_correct))})", ""]

    # ---------------- Table II: standalone accuracy
    rows = []
    for llm in LLMS:
        r = {"llm": llm}
        for mode in MODES:
            accs = [acc(P[(llm, mode, run)], y) for run in RUNS]
            for run, v in zip(RUNS, accs):
                r[f"{mode}_run{run}"] = round(v, 1)
            r[f"{mode}_mean_sd"] = fmt(accs)
        d = [acc(P[(llm, "fs", run)], y) - acc(P[(llm, "zs", run)], y) for run in RUNS]
        r["delta_fs_minus_zs_pp"] = fmt(d)
        ps = [mcnemar(P[(llm, "fs", run)] == y, P[(llm, "zs", run)] == y) for run in RUNS]
        r["mcnemar_p_fs_vs_zs"] = prange(ps)
        for run, p in zip(RUNS, ps):
            tests.append({"comparison": f"{llm}: few-shot vs zero-shot", "mode": "both", "run": run, "p": p})
        rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(os.path.join(a.out, "table2_standalone.csv"), index=False)
    md += ["## Table II – standalone top-1 accuracy (%)", "", t2.to_markdown(index=False), ""]

    # ---------------- Table III: R1(k) and voting baselines
    rows = []
    llm_acc = {(m, r): [acc(P[(l, m, r)], y) for l in LLMS] for m in MODES for r in RUNS}
    methods = [(f"R1(k={k})", (lambda m, r, k=k: r1(f, [P[(l, m, r)] for l in LLMS], k))) for k in range(1, 6)]
    methods += [("Pure LLM voting", lambda m, r: pure_vote([P[(l, m, r)] for l in LLMS], llm_acc[(m, r)])),
                ("LLM + FlakyLens voting", lambda m, r: llm_fl_vote(f, [P[(l, m, r)] for l in LLMS]))]
    store = {}
    for name, fn in methods:
        row = {"method": name}
        for mode in MODES:
            accs, ps = [], []
            for run in RUNS:
                pred = fn(mode, run)
                store[(name, mode, run)] = pred
                accs.append(acc(pred, y))
                p = mcnemar(pred == y, fl_correct)
                ps.append(p)
                tests.append({"comparison": f"{name} vs FlakyLens", "mode": mode, "run": run, "p": p})
            row[f"{MODE_NAME[mode]}_runs"] = " / ".join(f"{v:.1f}" for v in accs)
            row[f"{MODE_NAME[mode]}_mean_sd"] = fmt(accs)
            row[f"{MODE_NAME[mode]}_mcnemar_p_vs_FL"] = prange(ps)
        rows.append(row)
    # few-shot vs zero-shot at the system level, and R1(k=2) vs LLM + FlakyLens voting
    for run in RUNS:
        tests.append({"comparison": "R1(k=2): few-shot vs zero-shot", "mode": "both", "run": run,
                      "p": mcnemar(store[("R1(k=2)", "fs", run)] == y, store[("R1(k=2)", "zs", run)] == y)})
        for mode in MODES:
            tests.append({"comparison": "R1(k=2) vs LLM + FlakyLens voting", "mode": mode, "run": run,
                          "p": mcnemar(store[("R1(k=2)", mode, run)] == y, store[("LLM + FlakyLens voting", mode, run)] == y)})
    t3 = pd.DataFrame(rows)
    t3.to_csv(os.path.join(a.out, "table3_r1_and_voting.csv"), index=False)
    md += ["## Table III – R1(k) and voting baselines, top-1 accuracy (%)", "",
           "FlakyLens: 62.5% in every run. The LOFO-selected R1(k) row comes from scripts/analysis/extended_analysis.py.", "",
           t3.to_markdown(index=False), ""]

    # label changes of few-shot R1(k=2)
    md += ["### Label changes of few-shot R1(k=2)", ""]
    for run in RUNS:
        pred = store[("R1(k=2)", "fs", run)]
        ch = pred != f
        md.append(f"- run {run}: changed {int(ch.sum())}, wrong→correct {int(np.sum(ch & (pred == y)))}, "
                  f"correct→wrong {int(np.sum(ch & fl_correct))}, wrong→wrong {int(np.sum(ch & ~fl_correct & (pred != y)))}")
    md.append("")

    # ---------------- Table V: leave-one-LLM-out and unique-winner condition
    rows = []
    for out_llm in LLMS:
        keep = [l for l in LLMS if l != out_llm]
        row = {"configuration": f"Without {out_llm}"}
        for mode in MODES:
            accs, ps, drops = [], [], []
            for run in RUNS:
                pred = r1(f, [P[(l, mode, run)] for l in keep], 2)
                ref = store[("R1(k=2)", mode, run)]
                accs.append(acc(pred, y))
                drops.append(acc(pred, y) - acc(ref, y))
                p = mcnemar(pred == y, ref == y)
                ps.append(p)
                tests.append({"comparison": f"without {out_llm} vs R1(k=2)", "mode": mode, "run": run, "p": p})
            row[f"{MODE_NAME[mode]}_mean_sd"] = fmt(accs)
            row[f"{MODE_NAME[mode]}_change_pp_runs"] = " / ".join(f"{v:+.1f}" for v in drops)
            row[f"{MODE_NAME[mode]}_mcnemar_p_vs_ref"] = prange(ps)
        rows.append(row)
    t5 = pd.DataFrame(rows)
    t5.to_csv(os.path.join(a.out, "table5_leave_one_llm_out.csv"), index=False)

    rows = []
    for mode in MODES:
        accs, ps, diffs = [], [], []
        for run in RUNS:
            labs = [P[(l, mode, run)] for l in LLMS]
            pred = r1(f, labs, 2, unique=False, order=labs)
            ref = store[("R1(k=2)", mode, run)]
            accs.append(acc(pred, y))
            diffs.append(acc(pred, y) - acc(ref, y))
            ps.append(mcnemar(pred == y, ref == y))
        rows.append({"mode": MODE_NAME[mode], "accuracy_mean_sd": fmt(accs),
                     "change_vs_ref_pp_runs": " / ".join(f"{v:+.1f}" for v in diffs), "mcnemar_p_vs_ref": prange(ps)})
    t5b = pd.DataFrame(rows)
    t5b.to_csv(os.path.join(a.out, "table5_no_unique_winner.csv"), index=False)
    md += ["## Table V – leave-one-LLM-out (R1(k=2) with four LLMs)", "", t5.to_markdown(index=False), "",
           "### Table V – no unique-winner condition (ties broken by alphabetical LLM order)", "",
           t5b.to_markdown(index=False), "",
           "Non-flaky handling, weighted voting, confidence gating, single-LLM and subset rows: scripts/analysis/extended_analysis.py.", ""]

    # ---------------- Table VI: FlakyLens confusion matrix
    cm = pd.crosstab(pd.Series(y, name="actual"), pd.Series(f, name="predicted")).reindex(index=CATS, columns=CATS, fill_value=0)
    cm.to_csv(os.path.join(a.out, "table6_flakylens_confusion.csv"))
    md += ["## Table VI – FlakyLens confusion matrix", "", cm.to_markdown(), ""]

    # ---------------- Table VIII: consensus levels (few-shot)
    rows = []
    per_run = {}
    for run in RUNS:
        labs = [P[(l, "fs", run)] for l in LLMS]
        A = np.sum([lab == f for lab in labs], axis=0)
        lev = np.array([consensus_level(x) for x in A])
        post = store[("R1(k=2)", "fs", run)]
        for L in ["HIGH", "MEDIUM", "LOW"]:
            m = lev == L
            per_run.setdefault(L, []).append((int(m.sum()), int(np.sum(m & ~fl_correct)),
                                              100 * fl_correct[m].mean(), 100 * np.mean(post[m] == y[m])))
    for L in ["HIGH", "MEDIUM", "LOW"]:
        v = np.array(per_run[L], float)
        rows.append({"consensus": L, "tests_runs": " / ".join(str(int(x)) for x in v[:, 0]),
                     "tests_mean_sd": fmt(v[:, 0]), "errors_mean_sd": fmt(v[:, 1]),
                     "flakylens_acc_mean_sd": fmt(v[:, 2]), "after_r1k2_acc_mean_sd": fmt(v[:, 3])})
    t8 = pd.DataFrame(rows)
    t8.to_csv(os.path.join(a.out, "table8_consensus_levels.csv"), index=False)
    md += ["## Table VIII – consensus levels (few-shot)", "", t8.to_markdown(index=False), ""]

    # ---------------- RQ5: run-to-run stability
    rows = []
    for llm in LLMS:
        for mode in MODES:
            accs = [acc(P[(llm, mode, run)], y) for run in RUNS]
            same = [100 * np.mean(P[(llm, mode, run)] == P[(llm, mode, 1)]) for run in RUNS[1:]]
            rows.append({"llm": llm, "mode": MODE_NAME[mode], "accuracy_range_pp": round(max(accs) - min(accs), 2),
                         "top1_unchanged_vs_run1_pct": " / ".join(f"{v:.1f}" for v in same)})
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(a.out, "rq5_label_stability.csv"), index=False)
    md += ["## RQ5 – run-to-run stability", "", st.to_markdown(index=False), ""]

    pd.DataFrame(tests).to_csv(os.path.join(a.out, "mcnemar_tests.csv"), index=False)
    with open(os.path.join(a.out, "main_tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
