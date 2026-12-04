#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FlakyAdvisor - extended analysis of the saved predictions (no API calls).

Sections of report.md and the files written to csv/:
  1. Single LLM and LLM subsets selected by leave-one-fold-out (LOFO) validation; LOFO accuracy and
     disagreement AUROC of all 31 subsets; five-LLM vs Gemini disagreement AUROC (paired bootstrap).
       lofo_model_selection.csv, llm_subsets.csv, auroc_five_llm_vs_gemini.csv, fig/pareto_<mode>.png
  2. LOFO selection of k; split provenance (with --splits-dir); strict selection of k on each fold's own
     validation partition (with --val-preds).
       k_selection.csv, split_provenance.csv, fewshot_demonstrations.csv, strict_k_selection.csv
  3. Project-level inference: project bootstrap stratified by fold (LOFO selection repeated in every
     resample) and project sign-flip permutation test; results per fold.
       projects.csv, project_level_inference.csv, per_fold_accuracy.csv
  4. Baselines with LOFO-selected parameters (weighted voting, confidence gating); label changes by class.
       baselines.csv, label_changes.csv
  5. Per-class precision, recall, F1 and macro-F1 over all runs; confusion matrices;
     Concurrency tests relabelled as Async Wait.
       per_class_metrics.csv, confusion_matrices.csv, concurrency_as_asyncwait_cases.csv
  6. Handling of Non-flaky votes (two variants).
       nonflaky_handling.csv
  7. FlakyLens errors captured within an inspection limit, computed exactly under ties.
       disagreement_score_distribution.csv, error_capture.csv
  8. Error correlation between LLMs (Cohen's kappa, double fault) and wrong majorities.
       pairwise_error_correlation.csv, wrong_consensus.csv

Inputs
  --rows        FlakyLens predictions with columns fold, project, test_name, true_cat, top1, top1_prob, scope
                (data/flakylens_predictions.csv)
  --llm-dir     directory of <llm>__<zs|fs>__run<r>.jsonl files with fields key, project, test, ranking
                (data/llm_outputs)
  --splits-dir  optional: directory containing test_set_k.csv and valid_set_k.csv (and train_set_k.csv, if available)
  --val-preds   optional: CSV of the predictions of FlakyLens checkpoint k on valid_set_k
                (fold, project, test_name, top1[, true_cat])

Usage
  python scripts/analysis/extended_analysis.py --rows data/flakylens_predictions.csv \\
         --llm-dir data/llm_outputs --splits-dir data/splits --out results/extended_analysis

Output (in --out): report.md (summary by section), csv/ (full results), fig/ (plots of the LLM subsets).
"""
import argparse
import glob
import itertools
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

LAB = ["Async Wait", "Concurrency", "Time", "UC", "TOD"]
NF = "Non-flaky"
ALL6 = LAB + [NF]
LIDX = {c.lower(): i for i, c in enumerate(ALL6)}
LL = ["claude", "deepseek", "gemini", "llama", "openai"]
NAME = {"claude": "Claude", "deepseek": "DeepSeek", "gemini": "Gemini", "llama": "Llama", "openai": "OpenAI"}
INIT = {"claude": "C", "deepseek": "D", "gemini": "G", "llama": "L", "openai": "O"}
MODES = ["fs", "zs"]
MODE_NAME = {"fs": "few-shot", "zs": "zero-shot"}
TOK_PER_CALL = {"zs": 670, "fs": 1800}          # estimated from prompt length (Section VI-F of the paper)
FNAME = re.compile(r"^(?P<llm>[a-z0-9]+)__(?P<mode>zs|fs)__run(?P<run>\d+)\.jsonl$")
QS = [0.10, 0.20, 0.30, 0.50]

# Published numbers, used to check the inputs (tolerance 0.05 points after rounding)
PAPER = {
    "fl_acc": 62.5,
    ("r1k2", "fs"): [75.0, 74.3, 75.7], ("r1k2", "zs"): [71.8, 72.9, 73.6],
    ("lofo", "fs"): [75.0, 71.1, 75.7], ("lofo", "zs"): [70.4, 72.9, 73.6],
    ("gemfl_mean", "fs"): 76.7, ("gemfl_mean", "zs"): 76.1,
    ("auc5", "fs"): [0.778, 0.790, 0.788], ("auc5", "zs"): [0.732, 0.733, 0.742],
    "auc_conf": 0.657,
    ("nonf_mean", "fs"): 62.4, ("nonf_mean", "zs"): 56.2,
}


# ============================================================================ utilities
def lab_idx(x):
    if not isinstance(x, str):
        return -1
    return LIDX.get(x.strip().lower(), -1)


def pm(vals, d=1):
    v = np.asarray(vals, float)
    if len(v) == 0:
        return "-"
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.{d}f} ± {sd:.{d}f}"


def fmt_p(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def p_range(ps):
    ps = [p for p in ps if p == p]
    if not ps:
        return "-"
    a, b = fmt_p(min(ps)), fmt_p(max(ps))
    return a if a == b else f"{a}–{b}"


def md_table(headers, rows):
    out = ["| " + " | ".join(map(str, headers)) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)


def mcnemar_p(ca, cb):
    b = int((ca & ~cb).sum())
    c = int((~ca & cb).sum())
    return binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0


def auroc(score, pos):
    """AUROC with average ranks for ties (equivalent to the Mann-Whitney statistic)."""
    pos = np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(np.asarray(score, float))
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def per_class(y, pred):
    rows = []
    for c in range(5):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows.append((LAB[c], p * 100, r * 100, f * 100, tp + fn))
    return rows


def macro_f1(y, pred):
    cm = np.bincount(y * 6 + pred, minlength=36).reshape(6, 6)[:5]
    tp = np.diag(cm[:, :5]).astype(float)
    pp = cm[:, :5].sum(0) + 0.0
    sup = cm.sum(1) + 0.0
    p = np.divide(tp, pp, out=np.zeros(5), where=pp > 0)
    r = np.divide(tp, sup, out=np.zeros(5), where=sup > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(5), where=(p + r) > 0)
    return f.mean() * 100


# ============================================================================ data
class Data:
    def __init__(self, rows_path, llm_dir):
        allr = pd.read_csv(rows_path)
        if "scope" in allr.columns:
            fl = allr[allr["scope"] == "flaky"]
        else:
            fl = allr[allr["true_cat"] != NF]
        fl = fl.reset_index(drop=True)
        need = {"fold", "project", "test_name", "true_cat", "top1", "top1_prob"}
        miss = need - set(fl.columns)
        if miss:
            sys.exit(f"The predictions file lacks columns: {sorted(miss)}")
        self.allr, self.rows = allr, fl
        self.keys = (fl.fold.astype(int).astype(str) + "|" + fl.project.astype(str) + "|"
                     + fl.test_name.astype(str)).tolist()
        if len(set(self.keys)) != len(self.keys):
            sys.exit("Duplicate fold|project|test_name keys in the predictions file")
        self.N = len(fl)
        self.y = np.array([lab_idx(x) for x in fl.true_cat], np.int64)
        self.f = np.array([lab_idx(x) for x in fl.top1], np.int64)
        if not ((self.y >= 0) & (self.y < 5)).all():
            sys.exit("true_cat has a value outside the five flaky labels")
        if not ((self.f >= 0) & (self.f < 5)).all():
            sys.exit("top1 has a value outside the five flaky labels")
        self.fold = fl.fold.astype(int).values
        self.folds = sorted(set(self.fold.tolist()))
        self.conf = fl.top1_prob.astype(float).values
        pn = fl.project.astype(str).values
        self.proj_names = sorted(set(pn))
        pid = {p: i for i, p in enumerate(self.proj_names)}
        self.proj = np.array([pid[p] for p in pn], np.int64)
        self.proj_fold = {}
        for p, fo in zip(self.proj, self.fold):
            self.proj_fold.setdefault(int(p), set()).add(int(fo))
        self.multi_fold_projects = [self.proj_names[p] for p, s in self.proj_fold.items() if len(s) > 1]
        self.proj_idx = [np.where(self.proj == p)[0] for p in range(len(self.proj_names))]
        self.fold_projects = {h: sorted({int(p) for p in self.proj[self.fold == h]}) for h in self.folds}
        self.pos_by_name = {(str(a), str(b)): i for i, (a, b) in enumerate(zip(fl.project, fl.test_name))}
        self._load_llm(llm_dir)

    def _load_llm(self, d):
        pos = {k: i for i, k in enumerate(self.keys)}
        self.P, self.REASON, self.warn = {}, {}, []
        files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
        for path in files:
            m = FNAME.match(os.path.basename(path))
            if not m or m["llm"] not in LL:
                continue
            key = (m["llm"], m["mode"], int(m["run"]))
            pred = np.full(self.N, -1, np.int64)
            reason = [""] * self.N
            seen, unmatched = set(), 0
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    i = pos.get(r.get("key"))
                    if i is None:
                        i = self.pos_by_name.get((str(r.get("project")), str(r.get("test", "")).split("|")[-1]))
                    if i is None:
                        unmatched += 1
                        continue
                    rk = r.get("ranking") or []
                    pred[i] = lab_idx(rk[0]) if rk else -1
                    reason[i] = str(r.get("reason", ""))
                    seen.add(i)
            if len(seen) != self.N or unmatched:
                self.warn.append(f"{os.path.basename(path)}: matched {len(seen)}/{self.N} tests, {unmatched} unmatched lines")
            self.P[key] = pred
            self.REASON[key] = reason
        runs = sorted({k[2] for k in self.P})
        self.runs = [r for r in runs if all((l, m, r) in self.P for l in LL for m in MODES)]
        if not self.runs:
            sys.exit(f"No run with all 5 LLMs x 2 modes found in {d}")
        skipped = sorted(set(runs) - set(self.runs))
        if skipped:
            self.warn.append(f"Skipped runs with missing files: {skipped}")
        # one-hot votes over the 5 flaky labels and over 6 labels (with Non-flaky)
        self.OH5, self.OH6 = {}, {}
        for k, p in self.P.items():
            oh5 = np.zeros((self.N, 5), np.int64)
            ok = (p >= 0) & (p < 5)
            oh5[np.where(ok)[0], p[ok]] = 1
            oh6 = np.zeros((self.N, 6), np.int64)
            ok6 = p >= 0
            oh6[np.where(ok6)[0], p[ok6]] = 1
            self.OH5[k], self.OH6[k] = oh5, oh6

    def counts(self, mode, run, subset, six=False):
        oh = self.OH6 if six else self.OH5
        return sum(oh[(l, mode, run)] for l in subset)


# ============================================================================ rules and configuration selection
def r1_from_counts(C, f, k, allow_nf=True):
    top = C.max(1)
    nwin = (C == top[:, None]).sum(1)
    w = C.argmax(1)
    change = (top >= k) & (nwin == 1) & (w != f)
    if not allow_nf:
        change &= w != 5
    return np.where(change, w, f)


def plurality_label(C):
    """Unique winning flaky label (>= 1 vote), or -1 if there is none."""
    top = C.max(1)
    nwin = (C == top[:, None]).sum(1)
    return np.where((top >= 1) & (nwin == 1), C.argmax(1), -1)


def vote_with_fl(C, f):
    C2 = C.copy()
    C2[np.arange(len(f)), f] += 1
    lab = plurality_label(C2)
    return np.where(lab >= 0, lab, f)


def lofo_select(cands, y, fold, folds):
    """cands: list of (name, pred, priority). For each held-out fold, choose the candidate with the most correct
    predictions on the other folds; ties go to the higher priority. Returns (final pred, {fold: name})."""
    corr = [(c[1] == y) for c in cands]
    final = np.empty_like(y)
    chosen = {}
    for h in folds:
        tr, te = fold != h, fold == h
        best = max(range(len(cands)), key=lambda j: (int(corr[j][tr].sum()), cands[j][2]))
        final[te] = cands[best][1][te]
        chosen[h] = cands[best][0]
    return final, chosen


def lofo_from_corr(corr, prio, fold, folds, idx):
    """LOFO selection on bootstrap sample idx. corr: (K, N) bool. Returns accuracy (%)."""
    cs = corr[:, idx]
    fi = fold[idx]
    tot = 0
    for h in folds:
        tr = fi != h
        if not tr.any() or tr.all():
            continue
        sc = cs[:, tr].sum(1)
        best = max(range(len(prio)), key=lambda j: (sc[j], prio[j]))
        tot += int(cs[best, ~tr].sum())
    return tot / len(idx) * 100


def all_subsets():
    out = []
    for s in range(1, len(LL) + 1):
        out += [tuple(c) for c in itertools.combinations(LL, s)]
    return out


def sname(S):
    return "+".join(INIT[l] for l in S)


# ============================================================================ bootstrap and permutation
class Resampler:
    def __init__(self, D, seed):
        self.D = D
        self.rng = np.random.default_rng(seed)

    def test_level(self):
        return self.rng.integers(0, self.D.N, self.D.N)

    def cluster(self):
        parts = []
        for h in self.D.folds:
            ps = self.D.fold_projects[h]
            pick = self.rng.choice(ps, size=len(ps), replace=True)
            parts += [self.D.proj_idx[p] for p in pick]
        return np.concatenate(parts)


def ci(vals):
    v = np.asarray([x for x in vals if x == x])
    if len(v) == 0:
        return (float("nan"), float("nan"))
    return tuple(np.percentile(v, [2.5, 97.5]))


def signflip_p(ca, cb, proj, nproj, n_perm, rng):
    d = np.bincount(proj, weights=ca.astype(float) - cb.astype(float), minlength=nproj)
    d = d[np.abs(d) > 1e-12]
    if len(d) == 0:
        return 1.0
    T = abs(d.sum())
    if len(d) <= 20:
        S = ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1) * 2 - 1
        return float((np.abs(S @ d) >= T - 1e-9).mean())
    S = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(d)))
    return float(((np.abs(S @ d) >= T - 1e-9).sum() + 1) / (n_perm + 1))


# ============================================================================ triage
def capture_exact(score, err, q):
    """% of errors captured when the round(q*N) highest-scoring tests are inspected.
    Returns (expectation under random tie-breaking, minimum, maximum over all tie orders)."""
    N, E = len(score), int(err.sum())
    m = int(round(q * N))
    taken = e_taken = 0
    for v in np.unique(score)[::-1]:
        sel = score == v
        n, e = int(sel.sum()), int(err[sel].sum())
        if taken + n <= m:
            taken, e_taken = taken + n, e_taken + e
            if taken == m:
                break
            continue
        r = m - taken
        exp = e_taken + r * e / n
        lo = e_taken + max(0, r - (n - e))
        hi = e_taken + min(r, e)
        return exp / E * 100, lo / E * 100, hi / E * 100, (v, n, r)
    return e_taken / E * 100, e_taken / E * 100, e_taken / E * 100, None


def capture_mc(score, err, q, rng, reps=200):
    N, E = len(score), err.sum()
    m = int(round(q * N))
    vals = []
    for _ in range(reps):
        order = np.lexsort((rng.random(N), -score))
        vals.append(err[order[:m]].sum() / E * 100)
    return float(np.mean(vals))


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    cats = np.union1d(a, b)
    pe = float(sum((a == c).mean() * (b == c).mean() for c in cats))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


# ============================================================================ main analysis
class Analysis:
    def __init__(self, D, args):
        self.D, self.a = D, args
        self.out = args.out
        os.makedirs(os.path.join(self.out, "csv"), exist_ok=True)
        os.makedirs(os.path.join(self.out, "fig"), exist_ok=True)
        self.R = []           # markdown lines of the report
        self.rng = np.random.default_rng(args.seed)
        self.y, self.f, self.fold = D.y, D.f, D.fold
        self.err_fl = D.f != D.y
        self.subsets = all_subsets()
        self._precompute()

    # ------------------------------------------------------------------ output helpers
    def csv(self, name, df):
        df.to_csv(os.path.join(self.out, "csv", name), index=False, encoding="utf-8-sig")

    def h(self, text, lvl=2):
        self.R.append("\n" + "#" * lvl + " " + text + "\n")

    def p(self, text):
        self.R.append(text + "\n")

    def t(self, headers, rows):
        self.R.append(md_table(headers, rows) + "\n")

    # ------------------------------------------------------------------ fixed predictions for every (mode, run)
    def _precompute(self):
        D = self.D
        self.pred = {}      # (mode, run, method) -> pred
        self.chosen = {}    # (mode, run, method) -> {fold: name}
        self.cand_sub = {}  # (mode, run) -> list cands (subset, k)
        for m in MODES:
            for r in D.runs:
                C5 = D.counts(m, r, LL)
                for k in range(1, 6):
                    self.pred[(m, r, f"r1k{k}")] = r1_from_counts(C5, self.f, k)
                cands = [(f"k={k}", self.pred[(m, r, f"r1k{k}")], k) for k in range(1, 6)]
                self.pred[(m, r, "lofo")], self.chosen[(m, r, "lofo")] = lofo_select(cands, self.y, self.fold, D.folds)
                for l in LL:
                    self.pred[(m, r, f"solo_{l}")] = r1_from_counts(D.OH5[(l, m, r)], self.f, 1)
                    self.pred[(m, r, f"alone_{l}")] = D.P[(l, m, r)]
                self.pred[(m, r, "vote_fl")] = vote_with_fl(C5, self.f)
                C6 = D.counts(m, r, LL, six=True)
                self.pred[(m, r, "nonf_v1")] = r1_from_counts(C6, self.f, 2, allow_nf=True)
                self.pred[(m, r, "nonf_v2")] = r1_from_counts(C6, self.f, 2, allow_nf=False)
                # single LLM selected by LOFO
                cs = [(l, self.pred[(m, r, f"solo_{l}")], -i) for i, l in enumerate(LL)]
                self.pred[(m, r, "lofo_single")], self.chosen[(m, r, "lofo_single")] = \
                    lofo_select(cs, self.y, self.fold, D.folds)
                # LLM subset and k selected by LOFO
                cands = []
                for si, S in enumerate(self.subsets):
                    CS = D.counts(m, r, S)
                    for k in range(1, len(S) + 1):
                        cands.append((f"{sname(S)}|k={k}", r1_from_counts(CS, self.f, k), (-len(S), k, -si)))
                self.cand_sub[(m, r)] = cands
                self.pred[(m, r, "lofo_subset")], self.chosen[(m, r, "lofo_subset")] = \
                    lofo_select(cands, self.y, self.fold, D.folds)
        self.pred_fl = self.f

    def acc(self, pred):
        return float((pred == self.y).mean() * 100)

    def disagree5(self, m, r):
        return sum((self.D.P[(l, m, r)] != self.f).astype(int) for l in LL).astype(float)

    def disagree_sub(self, m, r, S):
        return sum((self.D.P[(l, m, r)] != self.f).astype(int) for l in S).astype(float)

    # ------------------------------------------------------------------ 0. input check
    def sanity(self):
        D = self.D
        self.h("0. Input check against the published numbers")
        self.p(f"- {D.N} flaky tests, {len(D.proj_names)} projects with flaky tests; folds: "
               + ", ".join(f"{h} ({int((D.fold == h).sum())} tests, {len(D.fold_projects[h])} projects)" for h in D.folds))
        self.p(f"- Runs analysed: {D.runs}")
        if D.multi_fold_projects:
            self.p(f"- **Warning:** {len(D.multi_fold_projects)} projects appear in several folds "
                   f"(the project bootstrap still runs; each test keeps its own fold): {D.multi_fold_projects[:5]}")
        for w in D.warn:
            self.p(f"- **Warning:** {w}")
        rows = []

        def chk(item, paper, got, tol, fmt="{:.1f}"):
            ok = all(abs(a - b) <= tol for a, b in zip(np.atleast_1d(paper), np.atleast_1d(got)))
            rows.append((item, ", ".join(fmt.format(x) for x in np.atleast_1d(paper)),
                         ", ".join(fmt.format(x) for x in np.atleast_1d(got)), "OK" if ok else "**MISMATCH**"))

        chk("FlakyLens top-1 (%)", PAPER["fl_acc"], self.acc(self.f), 0.05)
        if D.runs == [1, 2, 3]:
            for m in MODES:
                chk(f"R1(k=2) {MODE_NAME[m]} per run", PAPER[("r1k2", m)], [self.acc(self.pred[(m, r, 'r1k2')]) for r in D.runs], 0.051)
                chk(f"LOFO R1(k) {MODE_NAME[m]} per run", PAPER[("lofo", m)], [self.acc(self.pred[(m, r, 'lofo')]) for r in D.runs], 0.051)
                chk(f"Gemini + FlakyLens {MODE_NAME[m]} (mean)", PAPER[("gemfl_mean", m)],
                    np.mean([self.acc(self.pred[(m, r, 'solo_gemini')]) for r in D.runs]), 0.051)
                chk(f"Five-LLM disagreement AUROC {MODE_NAME[m]}", PAPER[("auc5", m)],
                    [auroc(self.disagree5(m, r), self.err_fl) for r in D.runs], 0.0006, "{:.3f}")
                chk(f"Non-flaky votes counted, {MODE_NAME[m]} (mean)", PAPER[("nonf_mean", m)],
                    np.mean([self.acc(self.pred[(m, r, 'nonf_v1')]) for r in D.runs]), 0.051)
        chk("AUROC 1 - confidence", PAPER["auc_conf"], auroc(1 - D.conf, self.err_fl), 0.0006, "{:.3f}")
        self.t(["Quantity", "Paper", "Recomputed", "Result"], rows)
        if any(r[3] != "OK" for r in rows):
            self.p("> Some quantities do not match: check that the predictions file and the LLM output directory are the "
                   "released ones before using the results below.")

    # ------------------------------------------------------------------ 1. single LLM and LLM subsets
    def models(self):
        D = self.D
        self.h("1. Single LLM and LLM subsets selected by leave-one-fold-out (LOFO) validation")
        self.p("For each held-out fold, the configuration is chosen only from the number of correct predictions on the "
               "other three folds and is then applied to that fold. Ties: single LLMs in alphabetical order; subsets "
               "prefer fewer LLMs, then a larger k. Fixed Gemini + FlakyLens is shown for reference only "
               "(it was identified after inspecting the benchmark).")
        methods = [("FlakyLens", None), ("Five-LLM LOFO R1(k)", "lofo"), ("R1(k=2) fixed", "r1k2"),
                   ("LOFO single LLM + FlakyLens", "lofo_single"), ("LOFO subset + k", "lofo_subset"),
                   ("Gemini + FlakyLens (exploratory)", "solo_gemini")]
        rows, recs = [], []
        for m in MODES:
            for label, key in methods:
                accs, p_fl, p_ref, p_proj = [], [], [], []
                for r in D.runs:
                    pr = self.f if key is None else self.pred[(m, r, key)]
                    ref = self.pred[(m, r, "lofo")]
                    accs.append(self.acc(pr))
                    c, cf, cr = pr == self.y, self.f == self.y, ref == self.y
                    p_fl.append(mcnemar_p(c, cf) if key else float("nan"))
                    p_ref.append(mcnemar_p(c, cr) if key not in (None, "lofo") else float("nan"))
                    p_proj.append(signflip_p(c, cr, D.proj, len(D.proj_names), self.a.perm, self.rng)
                                  if key not in (None, "lofo") else float("nan"))
                    recs.append({"mode": m, "run": r, "method": label, "acc": accs[-1],
                                 "chosen": json.dumps(self.chosen.get((m, r, key), {}), ensure_ascii=False) if key else ""})
                rows.append((MODE_NAME[m], label, " / ".join(f"{a:.1f}" for a in accs), pm(accs),
                             p_range(p_fl), p_range(p_ref), p_range(p_proj)))
        self.t(["Mode", "Method", "Run 1/2/3", "Mean ± SD", "McNemar p vs FlakyLens",
                "McNemar p vs five-LLM LOFO", "Project sign-flip p vs five-LLM LOFO"], rows)
        self.csv("lofo_model_selection.csv", pd.DataFrame(recs))
        sel = []
        for m in MODES:
            for r in D.runs:
                for key, proc in (("lofo_single", "single LLM"), ("lofo_subset", "subset and k"), ("lofo", "k (five LLMs)")):
                    sel.append((MODE_NAME[m], r, proc, ", ".join(f"f{h}: {v}" for h, v in self.chosen[(m, r, key)].items())))
        self.p("Configuration selected for each held-out fold (C/D/G/L/O = Claude/DeepSeek/Gemini/Llama/OpenAI):")
        self.t(["Mode", "Run", "Selection", "Choice per fold"], sel)

        # Pareto
        self.h("Accuracy and disagreement AUROC by number of LLM calls (all 31 subsets)", 3)
        prow = []
        for m in MODES:
            for S in self.subsets:
                accs, aucs = [], []
                for r in D.runs:
                    CS = D.counts(m, r, S)
                    cands = [(f"k={k}", r1_from_counts(CS, self.f, k), k) for k in range(1, len(S) + 1)]
                    pr, _ = lofo_select(cands, self.y, self.fold, D.folds)
                    accs.append(self.acc(pr))
                    aucs.append(auroc(self.disagree_sub(m, r, S), self.err_fl))
                prow.append({"mode": m, "subset": sname(S), "n_llm": len(S), "calls_per_test": len(S),
                             "est_input_tokens_per_test": len(S) * TOK_PER_CALL[m],
                             "acc_mean": np.mean(accs), "acc_sd": np.std(accs, ddof=1) if len(accs) > 1 else 0,
                             "auroc_mean": np.mean(aucs), "auroc_sd": np.std(aucs, ddof=1) if len(aucs) > 1 else 0})
        P = pd.DataFrame(prow)
        P["pareto_acc"] = False
        P["pareto_auroc"] = False
        for m in MODES:
            for col, flag in (("acc_mean", "pareto_acc"), ("auroc_mean", "pareto_auroc")):
                sub = P[P["mode"] == m].sort_values(["calls_per_test", col], ascending=[True, False])
                best = -1
                for i, row in sub.iterrows():
                    if row[col] > best + 1e-9:
                        P.loc[i, flag] = True
                        best = row[col]
        self.csv("llm_subsets.csv", P)
        for m in MODES:
            sub = P[(P["mode"] == m) & (P.pareto_acc | P.pareto_auroc)].sort_values("calls_per_test")
            self.p(f"**{MODE_NAME[m]}** – subsets on the Pareto front (all 31 subsets in `csv/llm_subsets.csv`):")
            self.t(["Subset", "Calls/test", "Estimated input tokens/test", "LOFO accuracy (%)", "Disagreement AUROC", "Pareto"],
                   [(r.subset, r.calls_per_test, r.est_input_tokens_per_test, f"{r.acc_mean:.1f} ± {r.acc_sd:.1f}",
                     f"{r.auroc_mean:.3f}", ("acc " if r.pareto_acc else "") + ("auroc" if r.pareto_auroc else ""))
                    for r in sub.itertuples()])
        self.p("Note: Llama runs locally, so the monetary cost of one call differs from that of the API models; "
               "tokens are estimated from prompt length.")
        self._plot_pareto(P)

        # AUROC 5 LLM vs Gemini
        self.h("Triage AUROC: five LLMs vs Gemini alone (paired bootstrap)", 3)
        rs = Resampler(D, self.a.seed + 1)
        rows, recs = [], []
        for m in MODES:
            for r in D.runs:
                s5, sg, sc = self.disagree5(m, r), (D.P[("gemini", m, r)] != self.f).astype(float), 1 - D.conf
                a5, ag, ac = auroc(s5, self.err_fl), auroc(sg, self.err_fl), auroc(sc, self.err_fl)
                dt, dc, dct, dcc = [], [], [], []
                for _ in range(self.a.boot):
                    for kind, lst, lst2 in (("t", dt, dct), ("c", dc, dcc)):
                        idx = rs.test_level() if kind == "t" else rs.cluster()
                        e = self.err_fl[idx]
                        if e.all() or (~e).all():
                            continue
                        x5 = auroc(s5[idx], e)
                        lst.append(x5 - auroc(sg[idx], e))
                        lst2.append(x5 - auroc(sc[idx], e))
                lo_t, hi_t = ci(dt)
                lo_c, hi_c = ci(dc)
                lo_ct, hi_ct = ci(dct)
                lo_cc, hi_cc = ci(dcc)
                rows.append((MODE_NAME[m], r, f"{a5:.3f}", f"{ag:.3f}", f"{a5 - ag:+.3f}",
                             f"[{lo_t:+.3f}; {hi_t:+.3f}]", f"[{lo_c:+.3f}; {hi_c:+.3f}]",
                             f"{a5 - ac:+.3f} [{lo_cc:+.3f}; {hi_cc:+.3f}]"))
                recs.append({"mode": m, "run": r, "auroc_5llm": a5, "auroc_gemini": ag, "auroc_conf": ac,
                             "diff_5_vs_gemini": a5 - ag, "ci_test_lo": lo_t, "ci_test_hi": hi_t,
                             "ci_project_lo": lo_c, "ci_project_hi": hi_c, "diff_5_vs_conf": a5 - ac,
                             "ci_conf_test_lo": lo_ct, "ci_conf_test_hi": hi_ct,
                             "ci_conf_project_lo": lo_cc, "ci_conf_project_hi": hi_cc})
        self.t(["Mode", "Run", "AUROC five LLMs", "AUROC Gemini", "Difference", "95% CI (tests)", "95% CI (projects)",
                "Five LLMs − confidence [CI (projects)]"], rows)
        self.csv("auroc_five_llm_vs_gemini.csv", pd.DataFrame(recs))

    def _plot_pareto(self, P):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            self.p("(matplotlib not available: subset plots skipped.)")
            return
        for m in MODES:
            sub = P[P["mode"] == m]
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
            for ax, col, flag, lab in ((axes[0], "acc_mean", "pareto_acc", "LOFO accuracy (%)"),
                                       (axes[1], "auroc_mean", "pareto_auroc", "Disagreement AUROC")):
                jit = (np.arange(len(sub)) % 7 - 3) * 0.04
                ax.scatter(sub.calls_per_test + jit, sub[col], s=14, color="#9aa7b4", zorder=2)
                fr = sub[sub[flag]].sort_values("calls_per_test")
                ax.plot(fr.calls_per_test, fr[col], "-o", color="#2b5c8a", ms=4, zorder=3)
                for row in fr.itertuples():
                    ax.annotate(row.subset, (row.calls_per_test, getattr(row, col)), textcoords="offset points",
                                xytext=(3, 4), fontsize=7)
                ax.set_xlabel("LLM calls per test")
                ax.set_ylabel(lab)
                ax.set_xticks(range(1, 6))
                ax.set_xlim(0.6, 5.9)
                ax.grid(alpha=0.3)
            fig.suptitle(f"LLM subsets ({MODE_NAME[m]}, mean over runs)", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(self.out, "fig", f"pareto_{m}.png"), dpi=200)
            plt.close(fig)
        self.p("Plots: `fig/pareto_fs.png`, `fig/pareto_zs.png`.")

    # ------------------------------------------------------------------ 2. selection of k
    def k_selection(self):
        D = self.D
        self.h("2. Leave-one-fold-out selection of k and split provenance")
        recs = []
        for m in MODES:
            for r in D.runs:
                for h in D.folds:
                    tr, te = self.fold != h, self.fold == h
                    inner_cnt = {k: int((self.pred[(m, r, f'r1k{k}')][tr] == self.y[tr]).sum()) for k in range(1, 6)}
                    inner = {k: inner_cnt[k] / max(1, int(tr.sum())) * 100 for k in range(1, 6)}
                    outer = {k: float((self.pred[(m, r, f'r1k{k}')][te] == self.y[te]).mean() * 100) for k in range(1, 6)}
                    ck = max(range(1, 6), key=lambda k: (inner_cnt[k], k))
                    bo = max(outer.values())
                    recs.append({"mode": m, "run": r, "outer_fold": h, "chosen_k": ck,
                                 "best_outer_k": [k for k in range(1, 6) if abs(outer[k] - bo) < 1e-9],
                                 "regret_pp": bo - outer[ck],
                                 **{f"inner_acc_k{k}": inner[k] for k in range(1, 6)},
                                 **{f"outer_acc_k{k}": outer[k] for k in range(1, 6)}})
        K = pd.DataFrame(recs)
        self.csv("k_selection.csv", K)
        rows = []
        for m in MODES:
            sub = K[K["mode"] == m]
            rows.append((MODE_NAME[m], len(sub), int((sub.chosen_k == 2).sum()),
                         int(sum(ck in b for ck, b in zip(sub.chosen_k, sub.best_outer_k))),
                         f"{sub.regret_pp.mean():.2f}", f"{sub.regret_pp.max():.2f}"))
        self.t(["Mode", "Selections", "k = 2 chosen", "Chosen k is best on the held-out fold",
                "Mean regret (pp)", "Maximum regret (pp)"], rows)
        self.p("Accuracy of every k on the three selection folds and on the held-out fold: `csv/k_selection.csv`.")
        if self.a.splits_dir:
            self.provenance()
        else:
            self.p("No `--splits-dir`: provenance check skipped.")
        if self.a.val_preds:
            self.strict_k()
        else:
            self.p("No `--val-preds`: strict selection of k skipped. It needs the predictions of checkpoint k on "
                   "`valid_set_k` (a FlakyLens run; no LLM calls).")

    def _find(self, pattern):
        hits = sorted(glob.glob(os.path.join(self.a.splits_dir, "**", pattern), recursive=True))
        return hits[0] if hits else None

    def provenance(self):
        D = self.D
        self.h("Split provenance per fold", 3)
        parts, assumed = {}, []
        for h in D.folds:
            te, va = self._find(f"test_set_{h}.csv"), self._find(f"valid_set_{h}.csv")
            if not te or not va:
                self.p(f"test_set_{h}.csv or valid_set_{h}.csv not found in {self.a.splits_dir}: provenance check skipped.")
                return
            tr = self._find(f"train_set_{h}.csv") or self._find(f"*train*_{h}.csv")
            parts[h] = {"test": pd.read_csv(te), "valid": pd.read_csv(va), "train": pd.read_csv(tr) if tr else None}
        allp = set()
        for h in D.folds:
            for k in ("test", "valid", "train"):
                if parts[h][k] is not None:
                    allp |= set(parts[h][k].project.astype(str))
        proj = {}
        for h in D.folds:
            te = set(parts[h]["test"].project.astype(str))
            va = set(parts[h]["valid"].project.astype(str))
            if parts[h]["train"] is not None:
                tr = set(parts[h]["train"].project.astype(str))
            else:
                tr = allp - te - va
                assumed.append(h)
            proj[h] = {"train": tr, "valid": va, "test": te}
        # map category codes to names (checked against the predictions file)
        agree = tot = 0
        for h in D.folds:
            t = parts[h]["test"]
            t = t[t.category != 5]
            for pj, tn, c in zip(t.project.astype(str), t.test_name.astype(str), t.category.astype(int)):
                i = D.pos_by_name.get((pj, tn))
                if i is not None:
                    tot += 1
                    agree += int(D.y[i] == c)
        cat_ok = tot > 0 and agree == tot
        # few-shot demonstrations: the same selection as pick_shots in the LLM runner
        demos = []
        for h in D.folds:
            v = parts[h]["valid"]
            v = v[v.category != 5].copy()
            v["n"] = v.full_code.astype(str).str.len()
            for cid in range(5):
                sub = v[(v.category == cid) & (v.n <= 1500)].copy()
                if sub.empty:
                    sub = v[v.category == cid].copy()
                sub["gap"] = (sub.n - 700).abs()
                sort_cols = ["gap", "id"] if "id" in sub.columns else ["gap"]
                for rr in sub.sort_values(sort_cols).head(self.a.shots_per_class).itertuples():
                    demos.append({"fold": h, "category": ALL6[cid] if cat_ok else cid, "id": getattr(rr, "id", ""),
                                  "project": str(rr.project), "test_name": str(rr.test_name)})
        Dm = pd.DataFrame(demos)
        self.csv("fewshot_demonstrations.csv", Dm)
        rows = []
        for h in D.folds:
            dproj = set(Dm[Dm.fold == h].project) if len(Dm) else set()
            na = h in assumed  # without a train file the train counts are not observed
            rows.append((h, "n/a" if na else len(proj[h]["train"]), len(proj[h]["valid"]), len(proj[h]["test"]),
                         "n/a" if na else len(proj[h]["test"] & proj[h]["train"]), len(proj[h]["test"] & proj[h]["valid"]),
                         len(dproj & proj[h]["test"]), "assumed" if na else "file"))
        self.t(["Fold", "Train projects", "Validation projects", "Test projects", "test ∩ train", "test ∩ valid",
                "Demos ∩ test", "Train partition"], rows)
        if assumed:
            self.p(f"Folds {assumed}: no train file; the train partition is taken as all projects − test − validation, "
                   "as in the project-grouped design of FlakyLens.")
        if not cat_ok:
            self.p(f"**Warning:** category codes in the splits do not match the labels of the predictions file ({agree}/{tot}); "
                   "demonstration labels are written as codes.")
        # indirect dependence of the selection of k for held-out fold j
        exp = []
        for j in D.folds:
            for i in D.folds:
                if i == j:
                    continue
                tj = proj[j]["test"]
                ckpt = len(tj & (proj[i]["train"] | proj[i]["valid"])) / max(1, len(tj)) * 100
                dproj = set(Dm[Dm.fold == i].project) if len(Dm) else set()
                exp.append({"outer_fold": j, "selection_fold": i,
                            "pct_outer_test_projects_in_ckpt_i_train_or_valid": ckpt,
                            "n_demos_of_fold_i_from_outer_test_projects": len(dproj & tj),
                            "n_flaky_tests_fold_i": int((self.fold == i).sum())})
        E = pd.DataFrame(exp)
        self.csv("split_provenance.csv", E)
        rows = [(int(r.outer_fold), int(r.selection_fold), f"{r.pct_outer_test_projects_in_ckpt_i_train_or_valid:.0f}%",
                 int(r.n_demos_of_fold_i_from_outer_test_projects), int(r.n_flaky_tests_fold_i)) for r in E.itertuples()]
        self.p("Indirect dependence: when k is selected for held-out fold j, the predictions on fold i (i ≠ j) come from "
               "checkpoint i and the demonstrations of fold i. The table shows how many test projects of fold j these "
               "components have seen.")
        self.t(["Held-out fold j", "Selection fold i", "% of j's test projects in train/validation of checkpoint i",
                "Demonstrations of fold i from j's test projects", "Flaky tests in fold i"], rows)
        self.p("The predictions evaluated on fold j are separated from fold j's projects when `test ∩ train`, "
               "`test ∩ valid` and `Demos ∩ test` are all 0.")

    def strict_k(self):
        D = self.D
        self.h("Strict selection of k (each fold's own validation partition)", 3)
        V = pd.read_csv(self.a.val_preds)
        if "true_cat" not in V.columns:
            if not self.a.splits_dir:
                self.p("`--val-preds` lacks true_cat and no `--splits-dir` is given: skipped.")
                return
            lab = {}
            for h in D.folds:
                v = pd.read_csv(self._find(f"valid_set_{h}.csv"))
                for pj, tn, c in zip(v.project.astype(str), v.test_name.astype(str), v.category.astype(int)):
                    lab[(h, pj, tn)] = ALL6[c]
            V["true_cat"] = [lab.get((int(a), str(b), str(c))) for a, b, c in zip(V.fold, V.project, V.test_name)]
        V = V[V.true_cat.isin(LAB)].copy()
        V["i"] = [D.pos_by_name.get((str(a), str(b))) for a, b in zip(V.project, V.test_name)]
        V = V[V.i.notna()].copy()
        V["i"] = V.i.astype(int)
        recs, rows = [], []
        for m in MODES:
            accs = []
            for r in D.runs:
                final = np.empty_like(self.y)
                ks = {}
                for h in D.folds:
                    vh = V[V.fold.astype(int) == h]
                    te = self.fold == h
                    if len(vh) == 0:
                        final[te] = self.pred[(m, r, "r1k2")][te]
                        ks[h] = "no data → k=2"
                        continue
                    ii = vh.i.values
                    yv = np.array([lab_idx(x) for x in vh.true_cat])
                    fv = np.array([lab_idx(x) for x in vh.top1])
                    Cv = sum(D.OH5[(l, m, r)][ii] for l in LL)
                    sc = {k: int((r1_from_counts(Cv, fv, k) == yv).sum()) for k in range(1, 6)}
                    k = max(range(1, 6), key=lambda kk: (sc[kk], kk))
                    ks[h] = k
                    final[te] = self.pred[(m, r, f"r1k{k}")][te]
                accs.append(self.acc(final))
                recs.append({"mode": m, "run": r, "acc": accs[-1], "chosen_k": json.dumps(ks, ensure_ascii=False),
                             "p_vs_fl": mcnemar_p(final == self.y, self.f == self.y)})
            rows.append((MODE_NAME[m], pm(accs), pm([self.acc(self.pred[(m, r, 'lofo')]) for r in D.runs]),
                         "; ".join(rr["chosen_k"] for rr in recs if rr["mode"] == m)))
        self.t(["Mode", "k selected on the fold's validation partition (%)", "Current LOFO selection (%)",
                "k per fold (each run)"], rows)
        self.csv("strict_k_selection.csv", pd.DataFrame(recs))
        self.p("The few-shot result is approximate: the few-shot label of a validation test was produced with the "
               "demonstrations of the fold in which that test is a test case.")

    # ------------------------------------------------------------------ 3. project-level inference
    def project_inference(self):
        D = self.D
        self.h("3. Project-level inference")
        sizes = np.array([len(ix) for ix in D.proj_idx])
        self.p(f"{len(D.proj_names)} projects with flaky tests; flaky tests per project: median {np.median(sizes):.0f}, "
               f"maximum {sizes.max()} ({D.proj_names[int(sizes.argmax())]}); "
               f"{int((sizes == 1).sum())} projects with a single flaky test.")
        self.csv("projects.csv", pd.DataFrame({"project": D.proj_names, "n_flaky": sizes,
                                                      "fold": [",".join(map(str, sorted(D.proj_fold[i]))) for i in range(len(sizes))]}))
        rs = Resampler(D, self.a.seed + 2)
        corrk = {(m, r): np.stack([self.pred[(m, r, f"r1k{k}")] == self.y for k in range(1, 6)]) for m in MODES for r in D.runs}
        rows, recs = [], []
        for m in MODES:
            for r in D.runs:
                c_fl = self.f == self.y
                c2 = self.pred[(m, r, "r1k2")] == self.y
                cn = self.pred[(m, r, "lofo")] == self.y
                cg = self.pred[(m, r, "solo_gemini")] == self.y
                s5, sc = self.disagree5(m, r), 1 - D.conf
                p2, pf = self.pred[(m, r, "r1k2")], self.f
                point = {"Δacc R1(k=2) − FL": c2.mean() * 100 - c_fl.mean() * 100,
                         "Δacc LOFO R1(k) − FL": cn.mean() * 100 - c_fl.mean() * 100,
                         "Δacc Gemini+FL − R1(k=2)": cg.mean() * 100 - c2.mean() * 100,
                         "Δmacro-F1 R1(k=2) − FL": macro_f1(self.y, p2) - macro_f1(self.y, pf),
                         "ΔAUROC disagreement − confidence": auroc(s5, self.err_fl) - auroc(sc, self.err_fl)}
                boots = {kind: {k: [] for k in point} for kind in ("t", "c")}
                for _ in range(self.a.boot):
                    for kind in ("t", "c"):
                        idx = rs.test_level() if kind == "t" else rs.cluster()
                        y, e = self.y[idx], self.err_fl[idx]
                        b = boots[kind]
                        b["Δacc R1(k=2) − FL"].append((c2[idx].mean() - c_fl[idx].mean()) * 100)
                        b["Δacc LOFO R1(k) − FL"].append(lofo_from_corr(corrk[(m, r)], list(range(1, 6)), self.fold, D.folds, idx)
                                                      - c_fl[idx].mean() * 100)
                        b["Δacc Gemini+FL − R1(k=2)"].append((cg[idx].mean() - c2[idx].mean()) * 100)
                        b["Δmacro-F1 R1(k=2) − FL"].append(macro_f1(y, p2[idx]) - macro_f1(y, pf[idx]))
                        b["ΔAUROC disagreement − confidence"].append(
                            auroc(s5[idx], e) - auroc(sc[idx], e) if (e.any() and (~e).any()) else float("nan"))
                perm = {"Δacc R1(k=2) − FL": signflip_p(c2, c_fl, D.proj, len(D.proj_names), self.a.perm, self.rng),
                        "Δacc LOFO R1(k) − FL": signflip_p(cn, c_fl, D.proj, len(D.proj_names), self.a.perm, self.rng),
                        "Δacc Gemini+FL − R1(k=2)": signflip_p(cg, c2, D.proj, len(D.proj_names), self.a.perm, self.rng)}
                for k, v in point.items():
                    lt, ht = ci(boots["t"][k])
                    lc, hc = ci(boots["c"][k])
                    recs.append({"mode": m, "run": r, "metric": k, "point": v, "ci_test_lo": lt, "ci_test_hi": ht,
                                 "ci_project_lo": lc, "ci_project_hi": hc, "signflip_p_project": perm.get(k, float("nan"))})
        Rr = pd.DataFrame(recs)
        self.csv("project_level_inference.csv", Rr)
        dec = lambda k: 3 if "AUROC" in k else 1
        for m in MODES:
            for k in Rr.metric.unique():
                sub = Rr[(Rr["mode"] == m) & (Rr.metric == k)]
                d = dec(k)
                rows.append((MODE_NAME[m], k, " / ".join(f"{x:+.{d}f}" for x in sub.point),
                             "; ".join(f"[{a:+.{d}f}, {b:+.{d}f}]" for a, b in zip(sub.ci_test_lo, sub.ci_test_hi)),
                             "; ".join(f"[{a:+.{d}f}, {b:+.{d}f}]" for a, b in zip(sub.ci_project_lo, sub.ci_project_hi)),
                             p_range(sub.signflip_p_project.tolist()),
                             f"{int(((sub.ci_project_lo > 0) | (sub.ci_project_hi < 0)).sum())}/{len(sub)}"))
        self.p("Project bootstrap: projects are resampled within each fold (keeping the fold structure); for LOFO R1(k), "
               f"k is selected again inside every resample. B = {self.a.boot}. Sign-flip: random sign changes of the "
               "per-project differences.")
        self.t(["Mode", "Quantity", "Estimate (run 1/2/3)", "95% CI (tests)", "95% CI (projects)",
                "Project sign-flip p", "Runs whose project CI excludes 0"], rows)
        # per fold
        frow, frec = [], []
        for h in D.folds:
            te = self.fold == h
            line = [h, int(te.sum()), len(D.fold_projects[h]), f"{(self.f[te] == self.y[te]).mean() * 100:.1f}"]
            for m in MODES:
                for key in ("r1k2", "lofo", "solo_gemini"):
                    v = [float((self.pred[(m, r, key)][te] == self.y[te]).mean() * 100) for r in D.runs]
                    line.append(pm(v))
                    frec.append({"fold": h, "mode": m, "method": {"r1k2": "R1(k=2)", "lofo": "LOFO R1(k)",
                                                                   "solo_gemini": "Gemini + FlakyLens"}[key], "acc_runs": v})
            frow.append(line)
        self.h("Results per fold (mean ± SD over runs)", 3)
        self.t(["Fold", "Tests", "Projects", "FlakyLens", "FS R1(k=2)", "FS LOFO R1(k)", "FS Gemini+FL",
                "ZS R1(k=2)", "ZS LOFO R1(k)", "ZS Gemini+FL"], frow)
        self.csv("per_fold_accuracy.csv", pd.DataFrame(frec))

    # ------------------------------------------------------------------ 4. baselines
    def baselines(self):
        D = self.D
        self.h("4. Baselines with parameters selected by leave-one-fold-out validation")
        self.p("- **Confidence-gated (five LLMs):** the FlakyLens label is replaced by the unique plurality label of the "
               "five LLMs when confidence < τ.\n"
               "- **Confidence-gated (Gemini):** the label is replaced by Gemini's label when confidence < τ "
               "(Gemini was identified post hoc; for reference only).\n"
               "- **Weighted voting:** each LLM and FlakyLens vote with a weight equal to their accuracy on the other "
               "three folds; ties keep the FlakyLens label.\n"
               "- τ is selected on the other three folds from a grid of confidence quantiles; ties choose the smaller τ "
               "(fewer changes).")
        taus = sorted(set([0.0] + list(np.quantile(D.conf, np.linspace(0.05, 1.0, 20))) + [0.9, 0.99, 0.999, 1.0 + 1e-9]))
        for m in MODES:
            for r in D.runs:
                C5 = D.counts(m, r, LL)
                alt5 = plurality_label(C5)
                g = D.P[("gemini", m, r)]
                altg = np.where((g >= 0) & (g < 5), g, -1)
                for name, alt in (("gate5", alt5), ("gategem", altg)):
                    cands = []
                    for ti, tau in enumerate(taus):
                        ch = (D.conf < tau) & (alt >= 0) & (alt != self.f)
                        cands.append((f"τ={tau:.6f}", np.where(ch, alt, self.f), -ti))
                    self.pred[(m, r, name)], self.chosen[(m, r, name)] = lofo_select(cands, self.y, self.fold, D.folds)
                final = np.empty_like(self.y)
                wsel = {}
                for h in D.folds:
                    tr, te = self.fold != h, self.fold == h
                    w = {l: float((D.P[(l, m, r)][tr] == self.y[tr]).mean()) for l in LL}
                    wf = float((self.f[tr] == self.y[tr]).mean())
                    S = sum(D.OH5[(l, m, r)] * w[l] for l in LL).astype(float)
                    S[np.arange(D.N), self.f] += wf
                    top = S.max(1)
                    nwin = (np.abs(S - top[:, None]) < 1e-12).sum(1)
                    pr = np.where(nwin == 1, S.argmax(1), self.f)
                    final[te] = pr[te]
                    wsel[h] = {**{l: round(w[l], 3) for l in LL}, "FlakyLens": round(wf, 3)}
                self.pred[(m, r, "wvote")], self.chosen[(m, r, "wvote")] = final, wsel
        methods = [("FlakyLens", None), ("R1(k=2) fixed", "r1k2"), ("Five-LLM LOFO R1(k)", "lofo"),
                   ("LLM + FlakyLens voting", "vote_fl"), ("Weighted voting (LOFO)", "wvote"),
                   ("Confidence-gated five LLMs (LOFO)", "gate5"), ("Confidence-gated Gemini (LOFO)", "gategem"),
                   ("Gemini + FlakyLens (exploratory)", "solo_gemini")]
        rows, recs, brk = [], [], []
        for m in MODES:
            for label, key in methods:
                accs, pf, p2, f1s = [], [], [], []
                for r in D.runs:
                    pr = self.f if key is None else self.pred[(m, r, key)]
                    c = pr == self.y
                    accs.append(self.acc(pr))
                    f1s.append(macro_f1(self.y, pr))
                    pf.append(mcnemar_p(c, self.f == self.y) if key else float("nan"))
                    p2.append(mcnemar_p(c, self.pred[(m, r, "r1k2")] == self.y) if key not in (None, "r1k2") else float("nan"))
                    recs.append({"mode": m, "run": r, "method": label, "acc": accs[-1], "macro_f1": f1s[-1],
                                 "params": json.dumps(self.chosen.get((m, r, key), {}), ensure_ascii=False)})
                    if key:
                        for cidx in range(5):
                            s = self.y == cidx
                            ch = pr != self.f
                            brk.append({"mode": m, "run": r, "method": label, "true_class": LAB[cidx],
                                        "n": int(s.sum()), "changed": int((ch & s).sum()),
                                        "fixed": int((ch & s & (self.f != self.y) & (pr == self.y)).sum()),
                                        "broken": int((ch & s & (self.f == self.y) & (pr != self.y)).sum()),
                                        "wrong_to_wrong": int((ch & s & (self.f != self.y) & (pr != self.y)).sum())})
                rows.append((MODE_NAME[m], label, pm(accs), pm(f1s), p_range(pf), p_range(p2)))
        self.t(["Mode", "Method", "Accuracy mean ± SD (%)", "Macro-F1 mean ± SD (%)", "McNemar p vs FlakyLens",
                "McNemar p vs R1(k=2)"], rows)
        self.csv("baselines.csv", pd.DataFrame(recs))
        B = pd.DataFrame(brk)
        self.csv("label_changes.csv", B)
        agg = B.groupby(["mode", "method"])[["changed", "fixed", "broken", "wrong_to_wrong"]].sum() / len(D.runs)
        rows = [(MODE_NAME[m], meth, f"{v.changed:.1f}", f"{v.fixed:.1f}", f"{v.broken:.1f}",
                 f"{v.wrong_to_wrong:.1f}", f"{v.fixed - v.broken:+.1f}") for (m, meth), v in agg.iterrows()]
        self.p("Label changes relative to FlakyLens (mean per run; by class in `csv/label_changes.csv`):")
        self.t(["Mode", "Method", "Changed", "Wrong → correct", "Correct → wrong", "Wrong → wrong", "Net"], rows)
        self.p("A comparison at an equal call budget (for example, five Gemini samples) needs new API calls and is not included.")

    # ------------------------------------------------------------------ 5. per-class metrics
    def per_class_metrics(self):
        D = self.D
        self.h("5. Per-class metrics over all runs")
        methods = [("FlakyLens", None), ("R1(k=2)", "r1k2"), ("LOFO R1(k)", "lofo"), ("Gemini + FlakyLens", "solo_gemini")]
        recs, cms = [], []
        for m in MODES:
            for label, key in methods:
                for r in D.runs:
                    pr = self.f if key is None else self.pred[(m, r, key)]
                    for (c, p, rc, f1, sup) in per_class(self.y, pr):
                        recs.append({"mode": m, "run": r, "method": label, "class": c, "precision": p, "recall": rc,
                                     "f1": f1, "support": sup})
                    recs.append({"mode": m, "run": r, "method": label, "class": "macro", "f1": macro_f1(self.y, pr)})
                    cm = np.zeros((5, 6), int)
                    np.add.at(cm, (self.y, pr), 1)
                    for i in range(5):
                        for j in range(6):
                            cms.append({"mode": m, "run": r, "method": label, "actual": LAB[i], "predicted": ALL6[j], "n": int(cm[i, j])})
        M = pd.DataFrame(recs)
        self.csv("per_class_metrics.csv", M)
        self.csv("confusion_matrices.csv", pd.DataFrame(cms))
        for m in MODES:
            rows = []
            for label, _ in methods:
                sub = M[(M["mode"] == m) & (M.method == label)]
                line = [label]
                for c in LAB:
                    s = sub[sub["class"] == c]
                    line.append(f"P {pm(s.precision)} / R {pm(s.recall)} / F1 {pm(s.f1)}")
                line.append(pm(sub[sub["class"] == "macro"].f1))
                rows.append(line)
            self.p(f"**{MODE_NAME[m]}** (mean ± SD over runs; FlakyLens does not depend on the run):")
            self.t(["Method"] + LAB + ["Macro-F1"], rows)
        # Concurrency tests relabelled as Async Wait (list for case analysis)
        ci_, cw = LAB.index("Concurrency"), LAB.index("Async Wait")
        cases = []
        for i in np.where(self.y == ci_)[0]:
            stuck = {m: sum(int(self.pred[(m, r, "r1k2")][i] == cw) for r in D.runs) for m in MODES}
            if stuck["fs"] == 0 and stuck["zs"] == 0:
                continue
            r0 = D.runs[0]
            row = {"key": D.keys[i], "flakylens": ALL6[self.f[i]],
                   "fs_runs_as_asyncwait": stuck["fs"], "zs_runs_as_asyncwait": stuck["zs"]}
            for l in LL:
                p = D.P[(l, "fs", r0)][i]
                row[f"{l}_fs_run{r0}"] = ALL6[p] if p >= 0 else ""
                row[f"{l}_fs_reason_run{r0}"] = D.REASON[(l, "fs", r0)][i]
            cases.append(row)
        self.csv("concurrency_as_asyncwait_cases.csv", pd.DataFrame(cases))
        self.p(f"{len(cases)} Concurrency tests receive Async Wait from R1(k=2) in at least one run or mode; the list with "
               "each LLM's label and reason (few-shot, first run) is in `csv/concurrency_as_asyncwait_cases.csv`.")

    # ------------------------------------------------------------------ 6. Non-flaky votes
    def nonflaky_votes(self):
        D = self.D
        self.h("6. Handling of Non-flaky votes")
        self.p("- **Reference R1(k=2):** only votes for the five flaky labels are counted; Non-flaky votes and unparsed "
               "responses are ignored.\n"
               "- **V1 (counted, may be output):** Non-flaky votes are counted like any label; if Non-flaky is the unique "
               "winner with ≥ 2 votes and differs from the FlakyLens label, the final label is Non-flaky (always wrong, "
               "because all 280 tests are flaky).\n"
               "- **V2 (counted, not output):** Non-flaky competes for the plurality, but if it wins, the FlakyLens label "
               "is kept.\n"
               "- Unparsed responses are not votes in any variant. Ties at the top keep the FlakyLens label.")
        rows, recs = [], []
        for m in MODES:
            for r in D.runs:
                C6 = D.counts(m, r, LL, six=True)
                top = C6.max(1)
                uniq = (C6 == top[:, None]).sum(1) == 1
                nf_win = uniq & (C6.argmax(1) == 5) & (top >= 2)
                ref = self.pred[(m, r, "r1k2")]
                v1, v2 = self.pred[(m, r, "nonf_v1")], self.pred[(m, r, "nonf_v2")]
                rec = {"mode": m, "run": r, "acc_ref": self.acc(ref), "acc_v1": self.acc(v1), "acc_v2": self.acc(v2),
                       "nf_unique_plurality_ge2": int(nf_win.sum()),
                       "v1_labels_to_nonflaky": int((v1 == 5).sum()),
                       "v1_ref_correct_now_wrong": int(((ref == self.y) & (v1 != self.y)).sum()),
                       "v2_diff_from_ref": int((v2 != ref).sum()),
                       "v2_ref_correct_now_wrong": int(((ref == self.y) & (v2 != self.y)).sum()),
                       "v2_ref_wrong_now_correct": int(((ref != self.y) & (v2 == self.y)).sum()),
                       "parse_fail_votes": int(sum((D.P[(l, m, r)] < 0).sum() for l in LL))}
                for l in LL:
                    rec[f"nf_votes_{l}"] = int((D.P[(l, m, r)] == 5).sum())
                recs.append(rec)
        Rr = pd.DataFrame(recs)
        self.csv("nonflaky_handling.csv", Rr)
        for m in MODES:
            s = Rr[Rr["mode"] == m]
            rows.append((MODE_NAME[m], pm(s.acc_ref), pm(s.acc_v1), pm(s.acc_v2), pm(s.nf_unique_plurality_ge2),
                         pm(s.v1_labels_to_nonflaky), pm(s.v2_diff_from_ref), pm(s.parse_fail_votes)))
        self.t(["Mode", "Reference (%)", "V1 (%)", "V2 (%)", "Tests won by Non-flaky (≥ 2 votes)", "V1: labels → Non-flaky",
                "V2: labels differing from the reference", "Unparsed votes"], rows)
        rows = []
        for m in MODES:
            s = Rr[Rr["mode"] == m]
            rows.append([MODE_NAME[m]] + [pm(s[f"nf_votes_{l}"]) for l in LL])
        self.p("Non-flaky answers of each LLM on the 280 flaky tests (mean ± SD over runs):")
        self.t(["Mode"] + [NAME[l] for l in LL], rows)

    # ------------------------------------------------------------------ 7. error capture
    def error_capture(self):
        D = self.D
        self.h("7. FlakyLens errors captured within an inspection limit (ties handled exactly)")
        self.p("Ranking score = number of LLMs whose top-1 label differs from FlakyLens (= 5 − A(x); unparsed responses "
               "count as different). Expected = all score levels above the cutoff are taken, and the level cut by the "
               "cutoff contributes in proportion to its error rate (equivalent to averaging over random tie-breaks). "
               "Range = minimum and maximum over all tie orders. Monte Carlo = 200 random tie-breaks. AUROC uses "
               "average ranks and does not depend on tie-breaking.")
        dist = []
        for m in MODES:
            for r in D.runs:
                s = self.disagree5(m, r)
                for v in range(6):
                    sel = s == v
                    dist.append({"mode": m, "run": r, "score": v, "consensus_A": 5 - v, "n_tests": int(sel.sum()),
                                 "flakylens_errors": int(self.err_fl[sel].sum())})
        Dd = pd.DataFrame(dist)
        self.csv("disagreement_score_distribution.csv", Dd)
        g = Dd.groupby(["mode", "score"])[["n_tests", "flakylens_errors"]].mean().reset_index()
        rows = [(MODE_NAME[r.mode], int(r.score), 5 - int(r.score), f"{r.n_tests:.1f}", f"{r.flakylens_errors:.1f}",
                 f"{(r.flakylens_errors / r.n_tests * 100) if r.n_tests else 0:.1f}") for r in g.itertuples()]
        self.p("Score distribution (mean over runs):")
        self.t(["Mode", "Score", "A(x)", "Tests", "FlakyLens errors", "Error rate (%)"], rows)
        recs = []
        rng = np.random.default_rng(self.a.seed)
        for m in MODES:
            for r in D.runs:
                scores = {"Five LLMs": self.disagree5(m, r), "Gemini": (D.P[("gemini", m, r)] != self.f).astype(float),
                          "1 − confidence": 1 - D.conf}
                for name, s in scores.items():
                    for q in QS:
                        exp, lo, hi, tie = capture_exact(s, self.err_fl, q)
                        recs.append({"mode": m, "run": r, "signal": name, "q": q, "budget_tests": int(round(q * D.N)),
                                     "expected": exp, "min": lo, "max": hi,
                                     "mc200": capture_mc(s, self.err_fl, q, rng) if name == "Five LLMs" else float("nan"),
                                     "tie_level": "" if tie is None else f"score={tie[0]:g}: {tie[2]}/{tie[1]} tests selected"})
        Cc = pd.DataFrame(recs)
        self.csv("error_capture.csv", Cc)
        rows = []
        for m in MODES:
            for name in ("Five LLMs", "Gemini", "1 − confidence"):
                for q in QS:
                    s = Cc[(Cc["mode"] == m) & (Cc.signal == name) & (Cc.q == q)]
                    rows.append((MODE_NAME[m], name, f"{int(q * 100)}%", " / ".join(f"{x:.1f}" for x in s.expected),
                                 "; ".join(f"[{a:.1f}, {b:.1f}]" for a, b in zip(s["min"], s["max"])),
                                 " / ".join(f"{x:.1f}" for x in s.mc200) if name == "Five LLMs" else "-",
                                 s.tie_level.iloc[0] if len(s) else ""))
        self.t(["Mode", "Signal", "Inspected", "Expected (run 1/2/3)", "Range over tie orders", "Monte Carlo (200 tie-breaks)",
                "Level cut (run 1)"], rows)

    # ------------------------------------------------------------------ 8. error correlation
    def error_correlation(self):
        D = self.D
        self.h("8. Error correlation between LLMs")
        self.p("Double fault = share of tests on which both LLMs are wrong; independence expectation = product of their "
               "error rates; same wrong label = both wrong with the same label. κ is computed on top-1 labels (an "
               "unparsed response is a separate label).")
        recs = []
        for m in MODES:
            for r in D.runs:
                for a, b in itertools.combinations(LL, 2):
                    pa, pb = D.P[(a, m, r)], D.P[(b, m, r)]
                    ea, eb = pa != self.y, pb != self.y
                    df_ = float((ea & eb).mean())
                    ind = float(ea.mean() * eb.mean())
                    phi = float(np.corrcoef(ea, eb)[0, 1]) if ea.std() > 0 and eb.std() > 0 else float("nan")
                    recs.append({"mode": m, "run": r, "pair": f"{NAME[a]}–{NAME[b]}", "kappa": kappa(pa, pb),
                                 "double_fault": df_ * 100, "independent_expectation": ind * 100,
                                 "ratio": df_ / ind if ind else float("nan"), "phi_errors": phi,
                                 "same_wrong_label": float((ea & eb & (pa == pb)).mean() * 100)})
        Pp = pd.DataFrame(recs)
        self.csv("pairwise_error_correlation.csv", Pp)
        for m in MODES:
            g = Pp[Pp["mode"] == m].groupby("pair")[["kappa", "double_fault", "independent_expectation", "ratio",
                                                       "phi_errors", "same_wrong_label"]].mean()
            self.p(f"**{MODE_NAME[m]}** (mean over runs):")
            self.t(["Pair", "κ", "Double fault (%)", "Independence expectation (%)", "Ratio", "Error φ", "Same wrong label (%)"],
                   [(i, f"{v.kappa:.2f}", f"{v.double_fault:.1f}", f"{v.independent_expectation:.1f}",
                     f"{v.ratio:.2f}", f"{v.phi_errors:.2f}", f"{v.same_wrong_label:.1f}") for i, v in g.iterrows()])
        recs, crow = [], []
        for m in MODES:
            for r in D.runs:
                C5 = D.counts(m, r, LL)
                Cw = C5.copy()
                Cw[np.arange(D.N), self.y] = 0
                maxw = Cw.max(1)
                wl = Cw.argmax(1)
                ref = self.pred[(m, r, "r1k2")]
                adopted = (maxw >= 3) & (ref == wl) & (ref != self.f)
                lab = plurality_label(C5)
                cnt = C5.max(1)
                row = {"mode": m, "run": r, "tests_ge3_same_wrong": int((maxw >= 3).sum()),
                       "tests_ge2_same_wrong": int((maxw >= 2).sum()),
                       "r1_adopted_wrong_consensus_ge3": int(adopted.sum())}
                for c in range(1, 6):
                    sel = (lab >= 0) & (cnt == c)
                    row[f"n_plurality_{c}"] = int(sel.sum())
                    row[f"acc_plurality_{c}"] = float((lab[sel] == self.y[sel]).mean() * 100) if sel.any() else float("nan")
                recs.append(row)
        W = pd.DataFrame(recs)
        self.csv("wrong_consensus.csv", W)
        rows = []
        for m in MODES:
            s = W[W["mode"] == m]
            rows.append((MODE_NAME[m], pm(s.tests_ge2_same_wrong), pm(s.tests_ge3_same_wrong),
                         pm(s.r1_adopted_wrong_consensus_ge3),
                         " / ".join((f"{s[f'acc_plurality_{c}'].mean():.0f}% (n≈{s[f'n_plurality_{c}'].mean():.0f})"
                                     if s[f'n_plurality_{c}'].sum() > 0 else "–") for c in range(1, 6))))
        self.t(["Mode", "Tests with ≥ 2 LLMs giving the same wrong label", "Tests with ≥ 3 LLMs giving the same wrong label",
                "R1(k=2) adopting a wrong majority of ≥ 3", "Accuracy of the plurality label by vote count 1/2/3/4/5"], rows)

    # ------------------------------------------------------------------ run
    def run(self):
        self.R.append("# FlakyAdvisor – extended analysis\n")
        self.p(f"Predictions: `{self.a.rows}` · LLM outputs: `{self.a.llm_dir}` · seed {self.a.seed} · bootstrap B = {self.a.boot} · "
               f"permutations = {self.a.perm}. No p-value is adjusted for multiple comparisons.")
        steps = [("0. Input check", self.sanity), ("1. Single LLM and LLM subsets", self.models),
                 ("2. Selection of k", self.k_selection), ("3. Project-level inference", self.project_inference),
                 ("4. Baselines", self.baselines), ("5. Per-class metrics", self.per_class_metrics),
                 ("6. Non-flaky votes", self.nonflaky_votes), ("7. Error capture", self.error_capture),
                 ("8. Error correlation", self.error_correlation)]
        for name, fn in steps:
            print(f"- {name} ...", flush=True)
            fn()
        path = os.path.join(self.out, "report.md")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.R))
        print(f"Done. Report: {path}; results: {os.path.join(self.out, 'csv')}")


def main():
    ap = argparse.ArgumentParser(description="FlakyAdvisor – extended analysis of the saved predictions")
    ap.add_argument("--rows", required=True, help="FlakyLens predictions, e.g. data/flakylens_predictions.csv")
    ap.add_argument("--llm-dir", required=True, help="directory of <llm>__<zs|fs>__run<r>.jsonl files, e.g. data/llm_outputs")
    ap.add_argument("--splits-dir", default=None, help="directory containing test_set_k.csv and valid_set_k.csv (and train_set_k.csv)")
    ap.add_argument("--val-preds", default=None, help="predictions of FlakyLens checkpoint k on valid_set_k")
    ap.add_argument("--shots-per-class", type=int, default=1)
    ap.add_argument("--out", default="results/extended_analysis")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perm", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    print("Reading data ...", flush=True)
    D = Data(args.rows, args.llm_dir)
    Analysis(D, args).run()


if __name__ == "__main__":
    main()
