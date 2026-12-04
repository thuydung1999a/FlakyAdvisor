#!/usr/bin/env python3
"""
FlakyAdvisor - query several LLMs (zero-shot and few-shot) on the 280 flaky tests of FlakeBench.

Runs on Kaggle (Llama needs a GPU). Do NOT put API keys in the code; load them from Kaggle Secrets as environment variables:
    OPENAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY, DEEPSEEK_API_KEY, HF_TOKEN (Llama only)

Usage (examples):
    python flakyadvisor_llm_runner.py --llms openai,gemini,claude,deepseek,llama --modes zs,fs --runs 3
    python flakyadvisor_llm_runner.py --llms claude --modes zs --limit 5 --dry-run     # show the prompt, no API call

Design:
  * Input: test_set_{1..4}.csv (280 flaky tests: category != 5) and valid_set_{1..4}.csv (source of the few-shot examples).
  * Few-shot: the examples come from valid_set_k of the SAME fold k. The projects of valid_set_k do not overlap with those
    of test_set_k (checked: no shared project), so nothing leaks. One example per flaky category (--shots-per-class).
  * Only the test method body (column full_code) is sent; no project name and no label.
  * Each (llm, mode, run) is written to <out>/<llm>__<mode>__run<r>.jsonl; a rerun skips tests already answered (resume).
  * Model names are set by environment variables (see MODEL_DEFAULTS); no code change is needed.
"""
import os, re, sys, json, glob, time, random, hashlib, argparse, threading, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

LABELS = ["Async Wait", "Concurrency", "Time", "UC", "TOD", "Non-flaky"]
CAT_NAME = {0: "Async Wait", 1: "Concurrency", 2: "Time", 3: "UC", 4: "TOD", 5: "Non-flaky"}
ALIASES = {
    "async wait": "Async Wait", "async": "Async Wait", "asyncwait": "Async Wait", "async_wait": "Async Wait",
    "concurrency": "Concurrency", "time": "Time",
    "uc": "UC", "unordered collection": "UC", "unordered collections": "UC", "unordered_collections": "UC",
    "tod": "TOD", "test order dependency": "TOD", "test order dependence": "TOD", "order dependency": "TOD",
    "non-flaky": "Non-flaky", "non flaky": "Non-flaky", "nonflaky": "Non-flaky", "not flaky": "Non-flaky",
}

# Default model names (the models used in the paper); override each with its environment variable.
MODEL_DEFAULTS = {
    "openai":   ("OPENAI_MODEL",   "gpt-6.1-sol"),
    "gemini":   ("GEMINI_MODEL",   "gemini-4-argon"),
    "claude":   ("CLAUDE_MODEL",   "claude-haiku-5-5"),
    "deepseek": ("DEEPSEEK_MODEL", "deepseek-flash"),
    "llama":    ("LLAMA_MODEL",    "meta-llama/Llama-3.1-8B-Instruct"),
}

SYSTEM = ("You are an expert in software testing who diagnoses the root cause of flaky tests in Java projects. "
          "You only see the source code of one test method. Answer with a single JSON object and nothing else.")

DEFINITIONS = """Categories (choose from exactly these six labels):
- "Async Wait": the test starts asynchronous work (threads, futures, callbacks, remote calls) and does not wait for it reliably (fixed sleep, short timeout, polling).
- "Concurrency": nondeterminism from the interaction of threads: data races, atomicity violations, deadlocks, unsynchronized shared data.
- "Time": the outcome depends on wall-clock time, time zone, locale of dates, timing precision or elapsed-time thresholds.
- "UC": the test assumes a fixed iteration order of an unordered collection or API (HashMap, HashSet, JSON/reflection field order, directory listing).
- "TOD": the outcome depends on the order tests run in, because of shared state set or left behind by other tests (static fields, files, global configuration, singletons).
- "Non-flaky": the test is deterministic; there is no flakiness cause."""

OUTPUT_SPEC = ('Output format: {"ranking": ["<most likely label>", "<second>", "<third>"], "reason": "<one sentence>"} '
               '(ranking holds up to three labels, most likely first).')

MAX_CODE_CHARS = 6000


def norm_label(s):
    if not isinstance(s, str):
        return None
    k = re.sub(r"\s+", " ", s.strip().strip('"').strip("'")).lower()
    return ALIASES.get(k)


def parse_response(text):
    """Return (ranking, reason). ranking is a list of normalized labels (at most 3); it is empty if parsing fails."""
    if not text:
        return [], ""
    m = re.search(r"\{.*\}", text, flags=re.S)
    data = None
    if m:
        try:
            data = json.loads(m.group(0))
        except Exception:
            data = None
    ranking, reason = [], ""
    if isinstance(data, dict):
        raw = data.get("ranking")
        if raw is None:
            raw = [data.get("label") or data.get("top1")]
        if isinstance(raw, str):
            raw = [raw]
        for x in raw or []:
            lab = norm_label(x)
            if lab and lab not in ranking:
                ranking.append(lab)
        reason = str(data.get("reason", ""))[:400]
    else:  # fallback: take the labels in the order they appear in the text
        hits = []
        for alias, lab in ALIASES.items():
            i = text.lower().find(alias)
            if i >= 0:
                hits.append((i, lab))
        for _, lab in sorted(hits):
            if lab not in ranking:
                ranking.append(lab)
    return ranking[:3], reason


def clip(code):
    code = str(code)
    return code if len(code) <= MAX_CODE_CHARS else code[:MAX_CODE_CHARS] + "\n// ... (truncated)"


def build_user_prompt(code, shots):
    parts = [DEFINITIONS, ""]
    if shots:
        parts.append("Here are labeled examples of flaky tests:")
        for i, (c, lab) in enumerate(shots, 1):
            parts += [f"Example {i}:", "```java", clip(c), "```", f'Answer: {{"ranking": ["{lab}"]}}', ""]
        parts.append("Now classify the following test.")
    else:
        parts.append("Classify the following test.")
    parts += ["```java", clip(code), "```", "", OUTPUT_SPEC]
    return "\n".join(parts)


def prompt_hash(mode):
    return hashlib.sha1((SYSTEM + DEFINITIONS + OUTPUT_SPEC + mode).encode()).hexdigest()[:8]


# ------------------------------------------------------------------ data
def find_csv(data_dir, name):
    """Find a file in data_dir, otherwise anywhere under /kaggle/input (it may be in another dataset)."""
    for root in (data_dir, os.environ.get("FALLBACK_DIR", "/kaggle/input")):
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not found in {data_dir} or /kaggle/input")


def load_flaky_tests(data_dir, folds):
    rows = []
    for k in folds:
        d = pd.read_csv(find_csv(data_dir, f"test_set_{k}.csv"))
        d = d[d.category != 5]
        for r in d.itertuples():
            rows.append({"fold": k, "project": r.project, "test": r.test_name, "code": r.full_code,
                         "true": CAT_NAME[int(r.category)]})
    return rows


def pick_shots(data_dir, fold, per_class, seed=42):
    """Few-shot examples of one fold: `per_class` examples per flaky category from valid_set_<fold>, preferring medium length."""
    d = pd.read_csv(find_csv(data_dir, f"valid_set_{fold}.csv"))
    d = d[d.category != 5].copy()
    d["n"] = d.full_code.str.len()
    shots = []
    for cid in range(5):
        sub = d[(d.category == cid) & (d.n <= 1500)].copy()
        if sub.empty:
            sub = d[d.category == cid].copy()
        sub["gap"] = (sub.n - 700).abs()
        for r in sub.sort_values(["gap", "id"]).head(per_class).itertuples():
            shots.append((r.full_code, CAT_NAME[cid]))
    random.Random(seed + fold).shuffle(shots)
    return shots


# ------------------------------------------------------------------ providers
def get_model(llm):
    env, default = MODEL_DEFAULTS[llm]
    return os.environ.get(env, default)


def make_caller(llm):
    model = get_model(llm)
    if llm == "openai":
        from openai import OpenAI
        cl = OpenAI()
        def call(system, user):
            r = cl.chat.completions.create(model=model, response_format={"type": "json_object"},
                                           messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return r.choices[0].message.content
    elif llm == "deepseek":
        from openai import OpenAI
        cl = OpenAI(base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"), api_key=os.environ["DEEPSEEK_API_KEY"])
        def call(system, user):
            r = cl.chat.completions.create(model=model, temperature=0, response_format={"type": "json_object"},
                                           messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return r.choices[0].message.content
    elif llm == "gemini":
        from google import genai
        from google.genai import types
        cl = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        def call(system, user):
            r = cl.models.generate_content(model=model, contents=user,
                                           config=types.GenerateContentConfig(system_instruction=system, response_mime_type="application/json"))
            return r.text
    elif llm == "claude":
        import anthropic
        cl = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        def call(system, user):
            r = cl.messages.create(model=model, max_tokens=1024, system=system, messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    elif llm == "llama":
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(model, token=os.environ.get("HF_TOKEN"))
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        lm = AutoModelForCausalLM.from_pretrained(model, quantization_config=quant, device_map="auto", token=os.environ.get("HF_TOKEN"))
        lm.eval()
        def call(system, user):
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            enc = {k: v.to(lm.device) for k, v in enc.items()}
            with torch.no_grad():
                out = lm.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
            return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    else:
        raise ValueError(f"Unsupported LLM: {llm}")
    return call, model


def make_mock(llm):
    """llm = mockNN: fake model for testing the code only, correct NN% of the time. NOT for real results."""
    acc = int(llm[4:] or 60) / 100.0
    def call_item(item, key):
        rnd = random.Random(hashlib.sha1((llm + key).encode()).hexdigest())
        lab = item["true"] if rnd.random() < acc else rnd.choice([x for x in LABELS if x != item["true"]])
        return json.dumps({"ranking": [lab], "reason": "mock"})
    return call_item


# ------------------------------------------------------------------ main loop
def run_config(llm, mode, run, tests, shots_by_fold, args, lock):
    path = os.path.join(args.out, f"{llm}__{mode}__run{run}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                if r.get("parse_ok"):  # failed records are retried
                    done.add(r["key"])
            except Exception:
                pass
    todo = [t for t in tests if f"{t['fold']}|{t['project']}|{t['test']}" not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[{llm}/{mode}/run{run}] {len(done)} done, {len(todo)} to go")
    if not todo:
        return
    is_mock = llm.startswith("mock")
    if is_mock:
        mock_call, model = make_mock(llm), "mock"
    elif args.dry_run:
        model = get_model(llm) if llm in MODEL_DEFAULTS else "?"
    else:
        call, model = make_caller(llm)
    phash = prompt_hash(mode)

    def work(t):
        key = f"{t['fold']}|{t['project']}|{t['test']}"
        user = build_user_prompt(t["code"], shots_by_fold[t["fold"]] if mode == "fs" else None)
        if args.dry_run:
            return key, t, None, user
        last = None
        for attempt in range(args.retries):
            try:
                text = mock_call(t, key) if is_mock else call(SYSTEM, user)
                ranking, reason = parse_response(text)
                if ranking:
                    return key, t, {"ranking": ranking, "reason": reason, "parse_ok": True}, user
                last = text
            except Exception as e:
                last = f"ERR {type(e).__name__}: {e} | " + traceback.format_exc()[-600:]
            time.sleep(min(2 ** attempt, 20))
        return key, t, {"ranking": [], "reason": "", "parse_ok": False, "raw": str(last)[:900]}, user

    workers = 1 if llm == "llama" else args.workers
    n_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, t) for t in todo]
        for i, f in enumerate(as_completed(futs), 1):
            key, t, res, user = f.result()
            if args.dry_run:
                print("=" * 80, f"\n[{llm}/{mode}] SYSTEM:\n{SYSTEM}\n\nUSER:\n{user[:3500]}\n")
                return
            rec = {"key": key, "fold": t["fold"], "project": t["project"], "test": t["test"], "llm": llm, "model": model,
                   "mode": mode, "run": run, "prompt": phash, "ts": int(time.time())}
            rec.update(res)
            with lock:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += res["parse_ok"]
            if i == 5 and n_ok == 0:  # the first 5 tests all failed: stop early to save cost and time
                for fu in futs:
                    fu.cancel()
                print(f"[{llm}/{mode}] the first 5 tests all failed; stopping. Example error:\n{res.get('raw', '')}")
                sys.exit(1)
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  (parse ok {n_ok})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llms", default="openai,gemini,claude,deepseek,llama")
    ap.add_argument("--modes", default="zs,fs", help="zs = zero-shot, fs = few-shot")
    ap.add_argument("--runs", type=int, default=1, help="number of repeated runs per configuration")
    ap.add_argument("--shots-per-class", type=int, default=1)
    ap.add_argument("--folds", default="1,2,3,4")
    ap.add_argument("--data-dir", default=os.environ.get("TEST_DIR", "/kaggle/input/flakylens-testsets"))
    ap.add_argument("--out", default="llm_results")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="run only the first N tests (for testing)")
    ap.add_argument("--dry-run", action="store_true", help="print the prompt without calling the LLM")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    folds = [int(x) for x in args.folds.split(",")]
    tests = load_flaky_tests(args.data_dir, folds)
    print(f"{len(tests)} flaky tests from folds {folds}")
    modes = args.modes.split(",")
    shots_by_fold = {k: pick_shots(args.data_dir, k, args.shots_per_class) for k in folds} if "fs" in modes else {}
    lock = threading.Lock()
    for llm in args.llms.split(","):
        for mode in modes:
            for run in range(1, args.runs + 1):
                run_config(llm.strip(), mode, run, tests, shots_by_fold, args, lock)
    meta = {"models": {l: get_model(l) for l in MODEL_DEFAULTS}, "shots_per_class": args.shots_per_class,
            "prompt_zs": prompt_hash("zs"), "prompt_fs": prompt_hash("fs"), "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(meta, open(os.path.join(args.out, "meta_runner.json"), "w", encoding="utf-8"), indent=1)
    print("Done. Results in", args.out)


if __name__ == "__main__":
    main()
