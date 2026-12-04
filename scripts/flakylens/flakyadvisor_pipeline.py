"""
FlakyAdvisor prototype pipeline (v3): Tier 1 + LLM step (two-LLM rule R1, agreement flag) + Tier 2 + Tier 3.

The FlakyAdvisor paper uses only Tier 1. Its outputs (fold, project, test_name, scope, true_cat, flaky, flaky_pred,
p_nonflaky, top1, top1_prob, top1_correct, top3, top3_hit) form data/flakylens_predictions.csv. The LLM step,
Tier 2 and Tier 3 belong to an earlier two-LLM prototype and are not part of the paper.

For each test the pipeline builds an "advisory":
  Tier 1 : top-3 category hypotheses from the published FlakyLens checkpoint (NOT retrained) and the flaky decision:
           a test is flaky when the most probable of the six classes is not Non-flaky. On FlakeBench this gives the
           same decisions as "sum of the five flaky probabilities >= probability of Non-flaky". Non-flaky tests stop here.
  LLM    : only for tests that Tier 1 flags as flaky, the top-1 labels of two LLMs (OpenAI, Gemini) from the test body.
           Source: (1) a *.jsonl cache (file name contains "openai"/"gemini"; key = "fold|id|test_name");
           (2) otherwise, with an API key in the environment and internet access, a direct call.
  Rule R1: if both LLMs give the same label and it is not Non-flaky, it becomes the final category; otherwise the
           FlakyLens top-1 is kept.
  Flag   : HIGH = both LLMs agree with the FlakyLens top-1; MEDIUM = exactly one agrees; LOW = none agrees;
           UNKNOWN = no LLM result.
  Tier 2 : evidence (greedy occlusion, 3 lines) for the top-3 hypotheses and the final category. The "reliable" flag only
           measures how faithful the evidence is to the model; it does not predict whether the label is correct.
  Tier 3 : class context (*_ctx.jsonl, wildfly/hadoop only) -> "shared global state" signal; for explanation only.

Modes:
  default         : all 280 flaky tests + up to NF_PER_PROJECT non-flaky tests with Tier-3 context per project (controls).
  --full-nonflaky : in addition, Tier 1 on ALL non-flaky tests of the four folds (8,294 tests) to count false alarms
                    exactly. data/flakylens_predictions.csv comes from this mode.

Usage (Kaggle or a machine with a GPU):
  python flakyadvisor_pipeline.py [--full-nonflaky] [--out-dir DIR] [--folds 1 2 3 4] [--no-code]
  Dataset paths: environment variables CKPT_DIR, TEST_DIR, T3_DIR, LLM_DIR (or edit the defaults below).
  API keys (only for direct LLM calls): OPENAI_API_KEY, GEMINI_API_KEY. Do NOT put keys in the code.

Output (in --out-dir):
  flakyadvisor_pipeline_rows.csv        : one row per test
  flakyadvisor_pipeline_summary.txt     : summary tables
  flakyadvisor_pipeline_advisories.json : full advisories of the flaky and control tests
                                          (with a "code" field unless --no-code is given)
  flakyadvisor_pipeline_meta.json       : run configuration (LLM model names, thresholds, seed, test counts, times)
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
import gc
import glob
import json
import math
import random
import re
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel, AutoConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ====== PATHS (set by environment variables, or edit the defaults) ======
CKPT_DIR = os.environ.get("CKPT_DIR", "/kaggle/input/flakylens-checkpoints")
TEST_DIR = os.environ.get("TEST_DIR", "/kaggle/input/flakylens-testsets")
# ===================================

MODEL_NAME = "microsoft/codebert-base"
MAX_LEN = 512
OUTPUT_LAYER = 6
BATCH = 16
K = 3                      # number of evidence lines
N_RANDOM_TRIALS = 8        # random trials for the baseline
THRESH = 0.10              # gap threshold for "reliable"
MIN_CANDS = 6              # too short (< 6 candidate lines): skipped, since 3 lines are almost the whole test
MAX_CANDS = 80             # too long: skipped (too many forward passes)
SEED = 42

CATEGORY_NAMES = {0: "Async Wait", 1: "Concurrency", 2: "Time", 3: "UC", 4: "TOD", 5: "Non-flaky"}
METHODS = ["single_line", "greedy"]


class BERT_Arch(nn.Module):
    def __init__(self, auto_model, output_layer):
        super(BERT_Arch, self).__init__()
        self.bert = auto_model
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(768, 512)
        self.fc2 = nn.Linear(512, output_layer)
        self.softmax = nn.LogSoftmax(dim=-1)
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, sent_id, mask, is_embedding=False):
        chunk_size = 512
        sent_id = sent_id.long()
        mask = mask.long()
        total_seq_length = sent_id.size(1)
        cls_hs = []
        for start in range(0, total_seq_length, chunk_size):
            end = min(start + chunk_size, total_seq_length)
            outputs = self.bert(sent_id[:, start:end], attention_mask=mask[:, start:end])
            cls_hs.append(outputs[1])
        cls_hs = torch.cat(cls_hs, dim=1)
        x = self.relu(self.fc1(cls_hs))
        x = self.dropout(x)
        x = self.fc2(x)
        return self.softmax(x)


def find_checkpoint(fold_idx):
    matches = glob.glob(os.path.join(CKPT_DIR, "**", f"*project_group_{fold_idx}.pt"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"Checkpoint of fold {fold_idx} not found in {CKPT_DIR}")
    return matches[0]


def load_model(ckpt_path):
    config = AutoConfig.from_pretrained(MODEL_NAME, return_dict=False, output_hidden_states=True)
    auto_model = AutoModel.from_pretrained(MODEL_NAME, config=config)
    model = BERT_Arch(auto_model, OUTPUT_LAYER)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()
    return model


# ---------------- Code lines ----------------

def comment_line_mask(code):
    lines = code.splitlines()
    commented, in_block = set(), False
    for i, line in enumerate(lines, start=1):
        s = line.strip()
        if in_block:
            commented.add(i)
            if "*/" in line:
                in_block = False
            continue
        if s.startswith("//"):
            commented.add(i)
            continue
        if "/*" in line:
            commented.add(i)
            if "*/" not in line[line.index("/*"):]:
                in_block = True
    return commented


def structural_line_mask(code):
    """Opening line of the method (first time the { depth goes from 0 to > 0) and the last closing line (back to 0)."""
    depth, open_line, close_line = 0, None, None
    for i, line in enumerate(code.splitlines(), start=1):
        prev = depth
        depth += line.count("{") - line.count("}")
        if prev == 0 and depth > 0 and open_line is None:
            open_line = i
        if depth == 0 and prev > 0:
            close_line = i
    return {x for x in (open_line, close_line) if x is not None}


def candidate_lines(code):
    """Lines eligible as evidence: not comments, not empty, not structural."""
    excluded = comment_line_mask(code) | structural_line_mask(code)
    return [i for i, l in enumerate(code.splitlines(), start=1) if i not in excluded and l.strip()]


def remove_lines(code, line_nos):
    s = set(line_nos)
    return "\n".join(l for i, l in enumerate(code.splitlines(), start=1) if i not in s)


def keep_only_lines(code, keep_nos):
    s = set(keep_nos)
    return "\n".join(l for i, l in enumerate(code.splitlines(), start=1) if i in s)


# ---------------- Batched forward pass ----------------

def batch_probs(model, tokenizer, codes, bs=BATCH):
    """Return an (N, 6) array of probabilities. Dynamic padding per batch, with attention mask."""
    out = []
    for i in range(0, len(codes), bs):
        chunk = codes[i:i + bs]
        enc = tokenizer(chunk, max_length=MAX_LEN, truncation=True, padding=True, return_tensors="pt")
        with torch.no_grad():
            lp = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        out.append(torch.exp(lp).cpu().numpy())
    return np.concatenate(out, axis=0)


# ---------------- Evidence selection ----------------

def select_single_line(model, tokenizer, code, cands, t, base):
    variants = [remove_lines(code, [c]) for c in cands]
    p = batch_probs(model, tokenizer, variants)[:, t]
    drops = base - p
    order = np.argsort(-drops)
    return [cands[j] for j in order[:K]]


def select_greedy(model, tokenizer, code, cands, t, base):
    sel = []
    for _ in range(K):
        rem = [c for c in cands if c not in sel]
        variants = [remove_lines(code, sel + [c]) for c in rem]
        p = batch_probs(model, tokenizer, variants)[:, t]
        sel.append(rem[int(np.argmin(p))])
    return sel


# ---------------- Evaluation: comprehensiveness and sufficiency ----------------

def evaluate_selection(model, tokenizer, code, sel, cands, t, base, rng):
    structural = structural_line_mask(code)
    pool = [c for c in cands if c not in sel]
    k = len(sel)
    rand_sets = [rng.sample(pool, k) for _ in range(N_RANDOM_TRIALS)] if len(pool) >= k else []

    variants = [remove_lines(code, sel)]                                   # comp: evidence
    variants += [remove_lines(code, r) for r in rand_sets]                 # comp: random
    variants += [keep_only_lines(code, set(sel) | structural)]             # suff: evidence
    variants += [keep_only_lines(code, set(r) | structural) for r in rand_sets]  # suff: random
    p = batch_probs(model, tokenizer, variants)[:, t]

    n = len(rand_sets)
    joint_drop = float(base - p[0])
    random_drop = float(np.mean(base - p[1:1 + n])) if n else 0.0
    suff_prob = float(p[1 + n])
    suff_random = float(np.mean(p[2 + n:2 + 2 * n])) if n else 0.0
    comp_gap = joint_drop - random_drop
    suff_gap = suff_prob - suff_random
    return {
        "joint_drop": joint_drop, "random_drop": random_drop, "comp_gap": comp_gap,
        "suff_prob": suff_prob, "suff_random": suff_random, "suff_gap": suff_gap,
        "comp_reliable": bool(comp_gap >= THRESH),
        "suff_reliable": bool(suff_gap >= THRESH),
        "both_reliable": bool(comp_gap >= THRESH and suff_gap >= THRESH),
    }


# ---------------- Statistics ----------------

def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def fmt_rate(k, n):
    if n == 0:
        return "   -   "
    lo, hi = wilson(k, n)
    return f"{k:>3}/{n:<3} {k / n:>4.0%} [{lo:>3.0%}-{hi:>3.0%}]"



# ======================= INTEGRATION =======================
T3_DIR = os.environ.get("T3_DIR", "/kaggle/input/flakylens-tier3")
LLM_DIR = os.environ.get("LLM_DIR", "/kaggle/input/flakylens-llm")
P_MIN_HYP = 0.02          # Tier 2 runs only for hypotheses with at least this probability
NF_PER_PROJECT = 30       # non-flaky tests with context per project (false-alarm controls)
LLM_CONFIG = {            # provider -> (model name, environment variable holding the key)  [edit for direct calls]
    "openai": ("gpt-6.1-sol", "OPENAI_API_KEY"),
    "gemini": ("gemini-4-argon", "GEMINI_API_KEY"),
}

GLOBAL_CALL = re.compile(r"\b[A-Z]\w*\.(?:set|init|initialize|reset|clear|register|install|configure)\w*\(|System\.(?:setProperty|setSecurityManager|setOut|setErr)\(")
SHARED_FS = re.compile(r"test\.build\.data|TEST_ROOT|TEST_DIR|testDir|/tmp|createTempFile|getTestDir|new File\(")
STATIC_MUT = re.compile(r"^\s*(?:private|protected|public)?\s*static\s+(?!final)[\w<>\[\], ?]+\s+\w+\s*(?:=|;)", re.M)
CATS6 = ["Async Wait", "Concurrency", "Time", "UC", "TOD", "Non-flaky"]

# ---------- LLM step (same prompt as tier3_llm_eval.py) ----------
LLM_PROMPT = """You are a software-testing expert. Classify the Java test below.
Categories:
- Async Wait: test does not properly wait for an asynchronous action (sleep/timeouts/callbacks/futures) before asserting.
- Concurrency: race conditions, threads, locks, synchronization between threads in the test or code under test.
- Time: depends on wall-clock time, timezones, dates, durations, timestamps.
- UC: relies on unordered collections/iteration order (HashMap/HashSet/reflection order, etc.).
- TOD: test-order dependency — passes or fails depending on which tests ran before it, because of shared state (static fields, global config, shared files/directories, singletons) that other tests set or leave behind.
- Non-flaky: the test is deterministic and none of the above applies.
Return ONLY JSON: {{"ranking": [<top 3 category names, most likely first>], "reason": "<one sentence>"}}

### Test method
{code}
"""


def _post(url, headers, body, tries=4):
    import urllib.request, urllib.error, time
    for i in range(tries):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 ** i * 2); continue
            raise RuntimeError(f"HTTP {e.code}")
        except Exception:
            time.sleep(2 ** i)
    raise RuntimeError("retries exhausted")


def llm_live(provider, code):
    model, env = LLM_CONFIG[provider]
    key = os.environ[env]
    prompt = LLM_PROMPT.format(code=code)
    if provider == "openai":
        r = _post("https://api.openai.com/v1/chat/completions", {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                  {"model": model, "messages": [{"role": "user", "content": prompt}], "response_format": {"type": "json_object"}})
        txt = r["choices"][0]["message"]["content"]
    else:
        r = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", {"x-goog-api-key": key, "Content-Type": "application/json"},
                  {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json"}})
        txt = r["candidates"][0]["content"]["parts"][0]["text"]
    j = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
    return [c for c in j.get("ranking", []) if c in CATS6]


def load_llm_cache():
    cache = {p: {} for p in LLM_CONFIG}
    for path in glob.glob(os.path.join(LLM_DIR, "**", "*.jsonl"), recursive=True):
        prov = next((p for p in LLM_CONFIG if p in os.path.basename(path).lower()), None)
        if not prov:
            continue
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("cond", "A") == "A" and r.get("ranking"):
                cache[prov][r["test"]] = r["ranking"]
    print("LLM cache:", {p: len(v) for p, v in cache.items()})
    return cache


def get_llm(provider, cache, key, code):
    if key in cache[provider]:
        return cache[provider][key][0], "cache"
    if os.environ.get(LLM_CONFIG[provider][1]):
        try:
            rk = llm_live(provider, code)
            if rk:
                cache[provider][key] = rk
                return rk[0], "live"
        except Exception as e:
            print(f"  [LLM {provider}] error: {e}")
    return None, "missing"


def decide(fl_top1, o, g):
    """Rule R1 and agreement level. Returns (final category, level, relabeled)."""
    if o is None or g is None:
        return fl_top1, "UNKNOWN", False
    final = o if (o == g and o != "Non-flaky") else fl_top1
    n_agree = int(o == fl_top1) + int(g == fl_top1)
    level = "HIGH" if n_agree == 2 else ("MEDIUM" if n_agree == 1 else "LOW")
    return final, level, final != fl_top1


# ---------- Tier 3 ----------
def load_tier3():
    ctx = {}
    for p in glob.glob(os.path.join(T3_DIR, "**", "*_ctx.jsonl"), recursive=True):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            ctx[(r["project"], r["test"])] = r["ctx"]
    print(f"Tier 3: {len(ctx)} tests with class context")
    return ctx


def tier3_signal(ctx):
    if ctx is None:
        return {"status": "no_context", "shared_state": False, "cues": []}
    cues = []
    if GLOBAL_CALL.search(ctx): cues.append("setUp/tearDown calls a method that sets global state")
    if SHARED_FS.search(ctx): cues.append("shared file or directory")
    if STATIC_MUT.search(ctx): cues.append("non-final static field")
    return {"status": "ok", "shared_state": bool(cues), "cues": cues}


def advise(model, tokenizer, code, probs, ctx, rng, final_cat=None):
    """Advisory of one test. Tier 2 runs for the Tier-1 top-3 and for the final category (if different)."""
    order = [int(i) for i in np.argsort(-probs[:5])][:3]
    if final_cat is not None and final_cat != "Non-flaky":
        fi = CATEGORY_NAMES_INV[final_cat]
        if fi not in order:
            order.append(fi)
    flaky = int(np.argmax(probs)) != 5
    cands = candidate_lines(code)
    lines_txt = code.splitlines()
    t3 = tier3_signal(ctx)
    hyps = []
    for rank, h in enumerate(order, start=1):
        d = {"rank": rank if rank <= 3 else None, "category": CATEGORY_NAMES[h], "prob": float(probs[h]), "evidence": None}
        if float(probs[h]) >= P_MIN_HYP and MIN_CANDS <= len(cands) <= MAX_CANDS:
            sel = select_greedy(model, tokenizer, code, cands, h, float(probs[h]))
            ev = evaluate_selection(model, tokenizer, code, sel, cands, h, float(probs[h]), rng)
            d["evidence"] = {"lines": sel, "code": [lines_txt[i - 1].strip() for i in sel], **ev}
        if CATEGORY_NAMES[h] == "TOD":
            d["static_signal"] = {"agreement": "supports" if t3["shared_state"] else ("no_signal" if t3["status"] == "ok" else "no_context"),
                                  "cues": t3["cues"]}
        hyps.append(d)
    return {"p_nonflaky": float(probs[5]), "flaky_pred": flaky, "hypotheses": hyps, "tier3": t3}


CATEGORY_NAMES_INV = {v: k for k, v in CATEGORY_NAMES.items()}


def pct(k, n):
    return f"{k}/{n} ({k / n:.0%})" if n else "-"


def light_advice(probs, ctx):
    """Short advisory for a test that Tier 1 considers non-flaky: no Tier 2 and no LLM call (the pipeline stops at Tier 1)."""
    order = [int(i) for i in np.argsort(-probs[:5])][:3]
    hyps = [{"rank": r, "category": CATEGORY_NAMES[h], "prob": float(probs[h]), "evidence": None} for r, h in enumerate(order, start=1)]
    return {"p_nonflaky": float(probs[5]), "flaky_pred": False, "hypotheses": hyps, "tier3": tier3_signal(ctx)}


def build_summary(df, full_nonflaky):
    L, add = [], lambda s="": L.append(s)
    fl = df[df.flaky == 1]
    nf_ctrl = df[df.scope == "nf_control"]
    nf_all = df[df.flaky == 0]
    add("=" * 90); add("FLAKYADVISOR PIPELINE v3: TIER 1 + LLM (R1) + TIER 2 + TIER 3"); add("=" * 90)
    add(f"Mode: {'--full-nonflaky (all non-flaky tests)' if full_nonflaky else 'default (non-flaky controls with context)'}")
    add(f"Flaky tests: {len(fl)}   |   non-flaky tests through Tier 1: {len(nf_all)}"
        + (f" (of which controls with context: {len(nf_ctrl)})" if full_nonflaky else ""))
    add("")
    add("--- TIER 1 ---")
    add(f"Flaky tests detected as flaky: {fmt_rate(int(fl.flaky_pred.sum()), len(fl))}")
    add(f"Non-flaky tests flagged as flaky (false alarms), out of {len(nf_all)}: {fmt_rate(int(nf_all.flaky_pred.sum()), len(nf_all))}")
    if full_nonflaky and len(nf_ctrl):
        add(f"  of which controls with context ({len(nf_ctrl)} tests): {fmt_rate(int(nf_ctrl.flaky_pred.sum()), len(nf_ctrl))}")
    tp, fp = int(fl.flaky_pred.sum()), int(nf_all.flaky_pred.sum())
    if tp + fp:
        add(f"Precision of the flaky gate: {tp}/{tp + fp} = {tp / (tp + fp):.2%}")
    fps = nf_all[nf_all.flaky_pred == 1]
    for _, r in fps.iterrows():
        add(f"    false alarm: fold {r.fold} | {r.project} | {r.test_name} | p_nonflaky={r.p_nonflaky:.3f} | final label={r.final_cat} | level={r.level}")
    add(f"Top-1 category correct (FlakyLens only): {fmt_rate(int(fl.top1_correct.sum()), len(fl))}")
    add(f"Top-3 contains the correct category:     {fmt_rate(int(fl.top3_hit.sum()), len(fl))}")
    add("")
    add("--- LLM STEP + RULE R1 (flaky tests flagged by Tier 1 that have LLM results) ---")
    s = fl[(fl.flaky_pred == 1) & (fl.level != "UNKNOWN")]
    add(f"With LLM results: {len(s)}/{int(fl.flaky_pred.sum())}")
    if len(s):
        add(f"FlakyLens top-1: {fmt_rate(int(s.top1_correct.sum()), len(s))}")
        add(f"After R1 (final category): {fmt_rate(int(s.final_correct.sum()), len(s))}")
        ch = s[s.relabeled]
        add(f"R1 relabels {len(ch)} tests: corrected {int((ch.final_correct & ~ch.top1_correct).sum())}, broken {int((~ch.final_correct & ch.top1_correct).sum())}")
        add("Per fold (FlakyLens -> after R1):")
        for f_, d in s.groupby("fold"):
            add(f"  fold {f_}: {d.top1_correct.mean():.1%} -> {d.final_correct.mean():.1%}  (n={len(d)})")
        add("")
        add("--- AGREEMENT FLAG ---")
        add(f"{'Level':<9}{'n':>5}{'FlakyLens correct':>18}{'Final correct':>22}{'Wrong after R1':>16}")
        for lv in ["HIGH", "MEDIUM", "LOW"]:
            d = s[s.level == lv]
            if len(d):
                add(f"{lv:<9}{len(d):>5}{d.top1_correct.mean():>18.0%}{d.final_correct.mean():>22.0%}{int((~d.final_correct).sum()):>16}")
    add("")
    add("--- TIER 2 (evidence for the top-1 hypothesis; for transparency only) ---")
    e = fl[fl.top1_has_evidence]
    add(f"With evidence: {len(e)}/{len(fl)}")
    for name, mask in [("reliable (comp & suff)", e.top1_reliable), ("not reliable", ~e.top1_reliable)]:
        d = e[mask]
        add(f"  {name:<24} n={len(d):>3}  top-1 correct {pct(int(d.top1_correct.sum()), len(d))}")
    add("")
    add("--- TIER 3 (explanation only; tests with context) ---")
    c = fl[fl.t3_status == "ok"]
    add(f"Flaky tests with context: {len(c)} | with a shared-state signal: {pct(int(c.t3_shared.sum()), len(c))}")
    ts = c[c.true_cat == "TOD"]
    if len(ts):
        add(f"  TOD: with signal {pct(int(ts.t3_shared.sum()), len(ts))} | top-1 correct with signal "
            f"{pct(int(ts[ts.t3_shared].top1_correct.sum()), int(ts.t3_shared.sum()))}, without "
            f"{pct(int(ts[~ts.t3_shared].top1_correct.sum()), int((~ts.t3_shared).sum()))}")
    add("")
    add("--- BY TRUE CATEGORY (flaky tests): FlakyLens top-1 -> after R1 ---")
    add(f"{'Category':<13}{'n':>4}{'FlakyLens':>11}{'After R1':>9}{'top-3':>8}")
    for cat in ["Async Wait", "Concurrency", "Time", "UC", "TOD"]:
        d = fl[fl.true_cat == cat]
        if not len(d): continue
        add(f"{cat:<13}{len(d):>4}{d.top1_correct.mean():>11.0%}{d.final_correct.mean():>9.0%}{d.top3_hit.mean():>8.0%}")
    return "\n".join(L)


def parse_args():
    ap = argparse.ArgumentParser(description="FlakyAdvisor prototype pipeline")
    ap.add_argument("--full-nonflaky", action="store_true", help="run Tier 1 on all non-flaky tests (exact count of false alarms)")
    ap.add_argument("--out-dir", default=".", help="output directory")
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--no-code", action="store_true", help="do not store the test code in advisories.json")
    args, _ = ap.parse_known_args()          # parse_known_args tolerates extra arguments in a notebook
    return args


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    started = datetime.datetime.now()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, truncation=True)
    rng = random.Random(SEED)
    t3 = load_tier3()
    llm = load_llm_cache()
    rows, advisories = [], []
    nf_taken = {}
    for fold in args.folds:
        print(f"\n===== FOLD {fold} =====")
        model = load_model(find_checkpoint(fold))
        df = pd.read_csv(os.path.join(TEST_DIR, f"test_set_{fold}.csv"))
        keep, scopes = [], {}
        for i, r in df.iterrows():
            if int(r["category"]) != 5:
                keep.append(i); scopes[i] = "flaky"
            elif (r["project"], r["test_name"]) in t3 and nf_taken.get(r["project"], 0) < NF_PER_PROJECT:
                nf_taken[r["project"]] = nf_taken.get(r["project"], 0) + 1
                keep.append(i); scopes[i] = "nf_control"
            elif args.full_nonflaky:
                keep.append(i); scopes[i] = "nf_other"
        df = df.loc[keep].copy()
        df["_orig"] = keep                               # original index, used to look up the scope
        df = df.reset_index(drop=True)
        codes = df["full_code"].astype(str).tolist()
        probs_all = batch_probs(model, tokenizer, codes)
        print(f"  {len(df)} tests")
        for idx, r in df.iterrows():
            t = int(r["category"]); code = codes[idx]; probs = probs_all[idx]
            scope = scopes[int(r["_orig"])]
            true_cat = CATEGORY_NAMES[t]
            fl_top1 = CATEGORY_NAMES[int(np.argsort(-probs[:5])[0])]
            flaky_pred = int(np.argmax(probs)) != 5
            key = f"{fold}|{r['id']}|{r['test_name']}"
            ctx = t3.get((r["project"], r["test_name"]))
            if scope == "nf_other" and not flaky_pred:   # correctly non-flaky: stop at Tier 1
                adv = light_advice(probs, ctx)
                o = g = None
                final, level, relabeled = "Non-flaky", "UNKNOWN", False
                adv["llm"] = {"openai": None, "gemini": None, "source": ""}
                adv["final_category"], adv["agreement_level"], adv["relabeled"] = final, level, relabeled
                adv["needs_manual_review"] = False
            else:
                o = g = None; src = ""
                if flaky_pred:                                # ask the LLMs only when Tier 1 flags the test as flaky
                    o, so = get_llm("openai", llm, key, code)
                    g, sg = get_llm("gemini", llm, key, code)
                    src = f"{so}/{sg}"
                final, level, relabeled = decide(fl_top1, o, g)
                adv = advise(model, tokenizer, code, probs, ctx, rng, final_cat=final)
                adv["llm"] = {"openai": o, "gemini": g, "source": src}
                adv["final_category"], adv["agreement_level"], adv["relabeled"] = final, level, relabeled
                adv["needs_manual_review"] = level == "LOW"
            if not args.no_code:
                adv["code"] = code
            hy = adv["hypotheses"]; names = [h["category"] for h in hy[:3]]
            e0 = hy[0]["evidence"]
            rows.append({"fold": fold, "project": r["project"], "test_name": r["test_name"], "scope": scope, "true_cat": true_cat,
                         "flaky": int(t != 5), "flaky_pred": int(flaky_pred), "p_nonflaky": adv["p_nonflaky"],
                         "top1": names[0], "top1_prob": hy[0]["prob"], "top1_correct": names[0] == true_cat,
                         "top3": "|".join(names), "top3_hit": true_cat in names,
                         "llm_openai": o, "llm_gemini": g, "level": level, "relabeled": relabeled,
                         "final_cat": final, "final_correct": final == true_cat,
                         "top1_has_evidence": e0 is not None, "top1_reliable": bool(e0 and e0["both_reliable"]),
                         "t3_status": adv["tier3"]["status"], "t3_shared": adv["tier3"]["shared_state"],
                         "t3_cues": "; ".join(adv["tier3"]["cues"])})
            if scope != "nf_other" or flaky_pred:            # no advisory for the thousands of correctly non-flaky tests
                advisories.append({"fold": fold, "project": r["project"], "test_name": r["test_name"], "true_category": true_cat, "advisory": adv})
            if len(rows) % 200 == 0:
                gc.collect(); torch.cuda.empty_cache()
        del model, probs_all
        gc.collect(); torch.cuda.empty_cache()

    out = pd.DataFrame(rows)
    p = lambda name: os.path.join(args.out_dir, name)
    out.to_csv(p("flakyadvisor_pipeline_rows.csv"), index=False)
    with open(p("flakyadvisor_pipeline_advisories.json"), "w", encoding="utf-8") as f:
        json.dump(advisories, f, ensure_ascii=False, indent=1)
    summary = build_summary(out, args.full_nonflaky)
    with open(p("flakyadvisor_pipeline_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)
    meta = {
        "started": started.isoformat(timespec="seconds"), "finished": datetime.datetime.now().isoformat(timespec="seconds"),
        "full_nonflaky": args.full_nonflaky, "folds": args.folds, "seed": SEED, "thresh_reliable": THRESH, "k_evidence": K,
        "n_random_trials": N_RANDOM_TRIALS, "p_min_hyp": P_MIN_HYP, "nf_per_project": NF_PER_PROJECT,
        "llm_models": {k: v[0] for k, v in LLM_CONFIG.items()},
        "n_rows": int(len(out)), "n_flaky": int((out.flaky == 1).sum()), "n_nonflaky": int((out.flaky == 0).sum()),
        "n_false_alarms": int(((out.flaky == 0) & (out.flaky_pred == 1)).sum()),
        "llm_source_counts": out.loc[out.flaky_pred == 1, "level"].value_counts().to_dict(),
    }
    with open(p("flakyadvisor_pipeline_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("\n" + summary)
    print(f"\nSaved to {args.out_dir}: rows.csv, summary.txt, advisories.json, meta.json")


if __name__ == "__main__":
    main()
