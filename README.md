# Replication package: FlakyAdvisor

Replication package for the paper *FlakyAdvisor: Hybrid Flaky Test Root-Cause Classification with FlakyLens and Large Language Models* (Trieu Thi Thuy Dung, University of Information Technology, VNU-HCM).

Archived on Zenodo: [doi:10.5281/zenodo.24814055](https://doi.org/10.5281/zenodo.24814055) (version 1.0.2).

The package contains every model prediction used in the paper: FlakyLens output for all 8,574 FlakeBench tests, and the five LLMs × two prompting modes × three runs on the 280 flaky tests. It also contains the exact prompts, the scripts that produced the predictions, and the scripts that compute every table and figure. All tables can be regenerated on a CPU in under a minute, without API keys.

## Contents

```
data/
  flakylens_predictions.csv      FlakyLens (published checkpoints, not retrained) on all 8,574 tests
  llm_outputs/                   30 JSONL files <llm>__<zs|fs>__run<1|2|3>.jsonl (280 records each),
                                 MANIFEST.csv (SHA-256, timestamps, provenance), meta_runner__*.json
  splits/
    split_index.csv              membership of the FlakyLens project-grouped test/validation splits
                                 (fold, partition, id, project, test, label, code length, SHA-256 of the code)
    original_files_sha256.csv    SHA-256 of the eight split files used (test_set_1..4.csv, valid_set_1..4.csv)
    fewshot_demonstrations.csv   the five few-shot demonstrations of each fold (IDs only)
prompts/                         system message and user prompt templates (zero-shot, few-shot)
scripts/
  analysis/reproduce_main_tables.py    Tables II, III, V (leave-one-LLM-out, unique-winner), VI, VIII; RQ5
  analysis/extended_analysis.py        Tables IV, V (other rows), VII, IX; LOFO selection of k and of LLMs,
                                       split provenance, project-level inference, baselines, error correlation
  analysis/make_figures.py             Figures 2-4
  llm/flakyadvisor_llm_runner.py       queries the five LLMs (needs API keys / GPU)
  llm/FlakyAdvisor_LLM_Kaggle.ipynb    Kaggle notebook that ran the runner
  flakylens/flakyadvisor_pipeline.py   FlakyLens inference that produced data/flakylens_predictions.csv
  tools/render_prompts.py              writes prompts/ from the runner and checks the prompt hashes
  tools/split_index.py                 builds / verifies data/splits against your copy of the splits
results/
  main_tables/, figures/               reference outputs of reproduce_main_tables.py and make_figures.py
```

## Quick start (reproduces the tables and figures)

Tested with Python 3.13 on Linux and Windows.

```bash
pip install -r requirements.txt
python scripts/analysis/reproduce_main_tables.py      # -> results/main_tables/
python scripts/analysis/extended_analysis.py \
       --rows data/flakylens_predictions.csv --llm-dir data/llm_outputs \
       --splits-dir data/splits --out results/extended_analysis
python scripts/analysis/make_figures.py               # -> results/figures/
```

`extended_analysis.py` uses seed 42, 2,000 bootstrap resamples and 20,000 sign-flip permutations (defaults) and runs in about 15 s. It writes `report.md` (a summary by section), `csv/` (the full results) and `fig/` (plots of the 31 LLM subsets) to `results/extended_analysis/`. Section 0 of `report.md` checks the inputs against the numbers published in the paper.

Without the FlakyLens split files, the script skips the provenance check and the few-shot demonstration table (`split_provenance.csv`, `fewshot_demonstrations.csv`) and produces everything else. To include them, place the eight split files in `data/splits/flakylens/` and check that they are the same files:

```bash
python scripts/tools/split_index.py verify --splits-dir data/splits/flakylens
```

## Where each result comes from

Numbering follows the paper. Paths are relative to `results/`; files in `extended_analysis/csv/` are created by `extended_analysis.py`.

| Paper item | Output file |
|---|---|
| Section V-A: FlakyLens baseline (280/280 detected, 1 false positive, 62.5% / 87.5% / MRR 0.739) | `main_tables/main_tables.md` |
| Section V-A: projects, split provenance, few-shot demonstrations | `extended_analysis/csv/projects.csv`, `split_provenance.csv`, `fewshot_demonstrations.csv` |
| Table II, Fig. 2: standalone LLM accuracy, McNemar few-shot vs zero-shot | `main_tables/table2_standalone.csv`, `figures/fig2_standalone.pdf` |
| Table III: R1(k), pure LLM voting, LLM + FlakyLens voting | `main_tables/table3_r1_and_voting.csv` |
| Table III, LOFO-selected R1(k); Section VI-B, choice of k | `extended_analysis/csv/lofo_model_selection.csv`, `k_selection.csv` |
| Section VI-B: label changes of R1(k = 2) | `main_tables/main_tables.md`, `extended_analysis/csv/label_changes.csv` |
| Table IV: project-level inference; per-fold gains | `extended_analysis/csv/project_level_inference.csv`, `per_fold_accuracy.csv`, `auroc_five_llm_vs_gemini.csv` |
| Table V: Non-flaky handling | `extended_analysis/csv/nonflaky_handling.csv` |
| Table V: unique-winner condition, leave-one-LLM-out | `main_tables/table5_no_unique_winner.csv`, `table5_leave_one_llm_out.csv` |
| Table V: weighted voting, confidence gating | `extended_analysis/csv/baselines.csv` |
| Table V, Fig. 3: single LLM, LLM subsets | `extended_analysis/csv/lofo_model_selection.csv`, `llm_subsets.csv`, `figures/fig4_subsets.pdf` |
| Section VI-C: error correlation between LLMs | `extended_analysis/csv/pairwise_error_correlation.csv`, `wrong_consensus.csv` |
| Table VI: FlakyLens confusion matrix | `main_tables/table6_flakylens_confusion.csv` |
| Table VII, Section VI-D: per-category metrics, Concurrency cases | `extended_analysis/csv/per_class_metrics.csv`, `confusion_matrices.csv`, `concurrency_as_asyncwait_cases.csv` |
| Table VIII, Fig. 4: consensus levels | `main_tables/table8_consensus_levels.csv`, `figures/fig3_consensus.pdf` |
| Table IX: AUROC, errors captured within an inspection limit | `extended_analysis/csv/auroc_five_llm_vs_gemini.csv`, `disagreement_score_distribution.csv`, `error_capture.csv` |
| Section VI-F: run-to-run stability | `main_tables/rq5_label_stability.csv` |

All numbers produced from this package are identical to the author's original run, except for differences of at most 1e-15 in one floating-point column (`phi_errors` in `pairwise_error_correlation.csv`).

## Levels of reproducibility

1. **Analysis from the released predictions:** exact. This is what the quick start does.
2. **Querying the LLMs again:** not expected to give identical labels. API models change and may be retired, and even across our own runs only 80.7–95.0% of the API models' top-1 labels stayed the same (DeepSeek included, despite a temperature of 0). Llama under greedy decoding gave identical labels in all runs.
3. **Running FlakyLens again:** needs the published FlakyLens checkpoints and split files and a GPU.

## Details needed to repeat the experiments

**FlakyLens.** The published checkpoints of the four project-grouped folds (`*project_group_<k>.pt`, CodeBERT `microsoft/codebert-base`, maximum length 512) are used without retraining. `scripts/flakylens/flakyadvisor_pipeline.py --full-nonflaky` scores all 8,574 tests. A test is passed to the LLMs when the most probable of the six output classes is not Non-flaky. The paper states the gate as P(Flaky | x) = Σ_c P(c | x) ≥ P(Non-flaky | x). The two rules give the same decision for all 8,574 tests: no test has P(Non-flaky) ≤ 0.5 while Non-flaky is still the most probable class. The initial label is the most probable of the five flaky classes; top-3 is ranked over those five classes. The pipeline script is a broader prototype that also contains a two-LLM rule and evidence and context stages. These are not part of the paper, and their columns were removed from `data/flakylens_predictions.csv`. Running those stages needs inputs that are not included here.

**LLMs.** The runner and the notebook need the API keys `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY` and `HF_TOKEN` (Kaggle Secrets or environment variables). No key appears in the code.

| Short name | Model ID | Generation settings |
|---|---|---|
| OpenAI | `gpt-6.1-sol` | provider defaults, JSON response format |
| Gemini | `gemini-4-argon` | provider defaults, JSON MIME type |
| Claude | `claude-haiku-5-5` | provider defaults, `max_tokens` 1024 |
| DeepSeek | `deepseek-flash` | temperature 0, JSON response format |
| Llama | `meta-llama/Llama-3.1-8B-Instruct` | local, 4-bit NF4 (bitsandbytes), greedy decoding, 200 new tokens |

- **Prompts.** The prompts are in `prompts/`. Each prompt contains only the test method body, truncated at 6,000 characters. The test name, project and labels are not included. The prompt hashes recorded in every output record (zero-shot `69530b28`, few-shot `769ec363`) are SHA-1 hashes of the system message, the category definitions, the output specification and the mode. `scripts/tools/render_prompts.py` recomputes them from the runner.
- **Few-shot demonstrations.** For each fold and each flaky category, the runner takes one test from that fold's validation partition: the test whose code has at most 1,500 characters and is closest to 700 characters, with ties broken by `id`. The five demonstrations are shuffled with seed 42 + fold. The selected tests are listed in `data/splits/fewshot_demonstrations.csv`.
- **Query dates.** All queries ran from 2026-11-08 to 2026-11-18 (UTC); `MANIFEST.csv` gives the time span of each file. DeepSeek run 1 was queried on 2026-11-12 with `deepseek-flash`. The `deepseek` entry `DeepSeek-V4.1-Flash-1017` in `meta_runner__run1_api.json` is the setting of the 2026-11-08 session and does not match the released records. Every DeepSeek record carries `model: deepseek-flash`.
- **Runner versions.** The included runner is the latest version, taken from the Kaggle notebook (last modified 2026-11-12), and was used for the later runs. Its comments and messages, like those of the notebook and the FlakyLens pipeline, were translated into English for this package; the prompts and the code are unchanged. The OpenAI, Gemini and Claude calls of run 1 (2026-11-08) used an earlier revision. It had the same prompts and differed only in how Llama inputs are passed to `generate`, retries of failed records and an early stop.
- **Output files.** Run 1 of the four API models was copied byte for byte. In runs 2 and 3, only the `run` field was rewritten to match the file name, because the original files recorded `run` = 1. `MANIFEST.csv` gives the SHA-256 of each original and released file. See `data/llm_outputs/README.md`.

**Splits.** The project-grouped splits are those of FlakyLens: four test folds with 2,229, 2,181, 2,199 and 1,965 tests, and their validation partitions. The split files contain the source code of tests from open-source projects and are not redistributed here. Obtain them from the FlakyLens artifact (FlakyLens/FlakeBench, https://github.com/UT-SE-Research/FlakyLens, archived at DOI 10.5281/zenodo.15761937). `data/splits/original_files_sha256.csv` identifies the exact files used.

## License

- Code in `scripts/`: MIT License (`LICENSE`).
- Data created for this study (`data/`, `prompts/`, `results/`): CC BY 4.0 (`LICENSE-DATA.md`).
- The Zenodo record is listed under CC BY 4.0; the scripts keep the MIT License.
- FlakeBench, the FlakyLens checkpoints and the split files remain under the terms of their authors. The test identifiers in `data/` refer to FlakeBench.

## Citation

Cite this package as: Trieu Thi Thuy Dung, *Replication package for FlakyAdvisor*, version 1.0.2, Zenodo, 2026, doi:10.5281/zenodo.24814055 (see also `CITATION.cff`). Please also cite FlakyLens and FlakeBench (Rahman et al., OOPSLA 2025, DOI 10.1145/3763098).
