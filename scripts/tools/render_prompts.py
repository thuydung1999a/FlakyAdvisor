#!/usr/bin/env python3
"""Write the exact prompt templates used by scripts/llm/flakyadvisor_llm_runner.py to prompts/
and check the prompt hashes recorded in data/llm_outputs (69530b28 zero-shot, 769ec363 few-shot).
The runner is loaded without calling any API."""
import importlib.util, os, sys
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(os.path.dirname(here))
spec = importlib.util.spec_from_file_location("runner", os.path.join(root, "scripts", "llm", "flakyadvisor_llm_runner.py"))
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
out = os.path.join(root, "prompts"); os.makedirs(out, exist_ok=True)
expected = {"zs": "69530b28", "fs": "769ec363"}
ok = True
for mode in ("zs", "fs"):
    h = R.prompt_hash(mode)
    print(f"{mode}: prompt hash {h} (expected {expected[mode]})", "OK" if h == expected[mode] else "MISMATCH")
    ok &= h == expected[mode]
shots = [(f"<DEMONSTRATION_{i}_TEST_METHOD_BODY>", f"<DEMONSTRATION_{i}_LABEL>") for i in range(1, 6)]
files = {
    "system_message.txt": R.SYSTEM,
    "user_prompt_zero_shot.txt": R.build_user_prompt("<TEST_METHOD_BODY>", []),
    "user_prompt_few_shot.txt": R.build_user_prompt("<TEST_METHOD_BODY>", shots),
}
for name, text in files.items():
    with open(os.path.join(out, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")
print("written:", ", ".join(files))
sys.exit(0 if ok else 1)
