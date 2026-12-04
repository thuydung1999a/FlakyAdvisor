# FlakyAdvisor – main tables reproduced from released predictions

## FlakyLens baseline (Section V-A)

- Flaky tests detected: 280/280; false positives: 1/8294; precision 99.64%
- Top-1 accuracy 62.5%, top-3 accuracy 87.5%, MRR@3 0.739
- Top-1 predictions with confidence > 0.99: 86.1% (incorrect ones: 81/105)

## Table II – standalone top-1 accuracy (%)

| llm      |   zs_run1 |   zs_run2 |   zs_run3 | zs_mean_sd   |   fs_run1 |   fs_run2 |   fs_run3 | fs_mean_sd   | delta_fs_minus_zs_pp   | mcnemar_p_fs_vs_zs   |
|:---------|----------:|----------:|----------:|:-------------|----------:|----------:|----------:|:-------------|:-----------------------|:---------------------|
| claude   |      50.7 |      50   |      51.8 | 50.8 ± 0.9   |      59.6 |      62.9 |      61.8 | 61.4 ± 1.6   | 10.6 ± 2.0             | <0.0001              |
| deepseek |      51.8 |      51.8 |      55   | 52.9 ± 1.9   |      56.8 |      56.8 |      58.9 | 57.5 ± 1.2   | 4.6 ± 0.6              | 0.0488–0.1081        |
| gemini   |      58.6 |      59.3 |      61.4 | 59.8 ± 1.5   |      65.4 |      66.1 |      63.9 | 65.1 ± 1.1   | 5.4 ± 2.5              | 0.0054–0.3604        |
| llama    |      47.5 |      47.5 |      47.5 | 47.5 ± 0.0   |      35.7 |      35.7 |      35.7 | 35.7 ± 0.0   | -11.8 ± 0.0            | 0.0015               |
| openai   |      51.1 |      50.4 |      49.3 | 50.2 ± 0.9   |      60.4 |      61.8 |      62.1 | 61.4 ± 0.9   | 11.2 ± 1.8             | <0.0001              |

## Table III – R1(k) and voting baselines, top-1 accuracy (%)

FlakyLens: 62.5% in every run. The LOFO-selected R1(k) row comes from scripts/analysis/extended_analysis.py.

| method                 | zero-shot_runs     | zero-shot_mean_sd   | zero-shot_mcnemar_p_vs_FL   | few-shot_runs      | few-shot_mean_sd   | few-shot_mcnemar_p_vs_FL   |
|:-----------------------|:-------------------|:--------------------|:----------------------------|:-------------------|:-------------------|:---------------------------|
| R1(k=1)                | 68.2 / 69.6 / 70.7 | 69.5 ± 1.3          | 0.0052–0.0599               | 75.0 / 73.2 / 74.6 | 74.3 ± 0.9         | <0.0001–0.0004             |
| R1(k=2)                | 71.8 / 72.9 / 73.6 | 72.7 ± 0.9          | <0.0001–0.0005              | 75.0 / 74.3 / 75.7 | 75.0 ± 0.7         | <0.0001                    |
| R1(k=3)                | 70.0 / 71.1 / 71.1 | 70.7 ± 0.6          | 0.0007–0.0031               | 72.5 / 71.4 / 73.2 | 72.4 ± 0.9         | <0.0001–0.0010             |
| R1(k=4)                | 70.7 / 69.3 / 68.9 | 69.6 ± 0.9          | <0.0001–0.0021              | 70.0 / 71.1 / 71.4 | 70.8 ± 0.7         | <0.0001–0.0003             |
| R1(k=5)                | 65.0 / 64.3 / 64.6 | 64.6 ± 0.4          | 0.0654–0.1797               | 64.6 / 64.6 / 65.4 | 64.9 ± 0.4         | 0.0215–0.0703              |
| Pure LLM voting        | 53.6 / 57.5 / 57.1 | 56.1 ± 2.2          | 0.0154–0.2065               | 60.4 / 63.6 / 63.9 | 62.6 ± 2.0         | 0.6063–0.8304              |
| LLM + FlakyLens voting | 72.1 / 71.8 / 72.5 | 72.1 ± 0.4          | <0.0001–0.0003              | 72.5 / 72.9 / 73.6 | 73.0 ± 0.5         | <0.0001                    |

### Label changes of few-shot R1(k=2)

- run 1: changed 73, wrong→correct 48, correct→wrong 13, wrong→wrong 12
- run 2: changed 74, wrong→correct 48, correct→wrong 15, wrong→wrong 11
- run 3: changed 76, wrong→correct 50, correct→wrong 13, wrong→wrong 13

## Table V – leave-one-LLM-out (R1(k=2) with four LLMs)

| configuration    | zero-shot_mean_sd   | zero-shot_change_pp_runs   | zero-shot_mcnemar_p_vs_ref   | few-shot_mean_sd   | few-shot_change_pp_runs   | few-shot_mcnemar_p_vs_ref   |
|:-----------------|:--------------------|:---------------------------|:-----------------------------|:-------------------|:--------------------------|:----------------------------|
| Without claude   | 73.1 ± 1.1          | +0.4 / +0.0 / +0.7         | 0.6250–1.0000                | 74.6 ± 0.7         | -1.1 / +1.1 / -1.1        | 0.5488–0.5811               |
| Without deepseek | 72.5 ± 1.1          | -0.4 / +0.7 / -1.1         | 0.4531–1.0000                | 74.8 ± 0.4         | -0.7 / +0.7 / -0.7        | 0.7539                      |
| Without gemini   | 70.2 ± 0.7          | -2.1 / -2.9 / -2.5         | 0.0078–0.0391                | 72.4 ± 0.2         | -2.5 / -2.1 / -3.2        | 0.0117–0.2101               |
| Without llama    | 71.3 ± 0.4          | -0.7 / -1.1 / -2.5         | 0.0156–0.6875                | 73.8 ± 0.9         | -1.1 / -1.4 / -1.1        | 0.2891–0.5078               |
| Without openai   | 72.4 ± 0.8          | -0.4 / +0.0 / -0.7         | 0.6250–1.0000                | 72.5 ± 0.4         | -2.5 / -2.1 / -2.9        | 0.0386–0.2101               |

### Table V – no unique-winner condition (ties broken by alphabetical LLM order)

| mode      | accuracy_mean_sd   | change_vs_ref_pp_runs   | mcnemar_p_vs_ref   |
|:----------|:-------------------|:------------------------|:-------------------|
| zero-shot | 72.5 ± 0.6         | +0.0 / +0.0 / -0.7      | 0.5000–1.0000      |
| few-shot  | 75.1 ± 0.5         | +0.0 / +0.4 / +0.0      | 1.0000             |

Non-flaky handling, weighted voting, confidence gating, single-LLM and subset rows: scripts/analysis/extended_analysis.py.

## Table VI – FlakyLens confusion matrix

| actual      |   Async Wait |   Concurrency |   Time |   UC |   TOD |
|:------------|-------------:|--------------:|-------:|-----:|------:|
| Async Wait  |           50 |             7 |      4 |    5 |    10 |
| Concurrency |           20 |            12 |      2 |    2 |     1 |
| Time        |            4 |             0 |     26 |    2 |     1 |
| UC          |            3 |             0 |      1 |   34 |     3 |
| TOD         |           13 |            11 |      6 |   10 |    53 |

## Table VIII – consensus levels (few-shot)

| consensus   | tests_runs      | tests_mean_sd   | errors_mean_sd   | flakylens_acc_mean_sd   | after_r1k2_acc_mean_sd   |
|:------------|:----------------|:----------------|:-----------------|:------------------------|:-------------------------|
| HIGH        | 118 / 121 / 118 | 119.0 ± 1.7     | 19.3 ± 0.6       | 83.8 ± 0.2              | 83.8 ± 0.2               |
| MEDIUM      | 68 / 64 / 64    | 65.3 ± 2.3      | 19.0 ± 1.0       | 70.9 ± 0.8              | 74.5 ± 3.9               |
| LOW         | 94 / 95 / 98    | 95.7 ± 2.1      | 66.7 ± 1.2       | 30.3 ± 0.5              | 64.5 ± 0.7               |

## RQ5 – run-to-run stability

| llm      | mode      |   accuracy_range_pp | top1_unchanged_vs_run1_pct   |
|:---------|:----------|--------------------:|:-----------------------------|
| claude   | zero-shot |                1.79 | 86.4 / 86.4                  |
| claude   | few-shot  |                3.21 | 89.3 / 94.6                  |
| deepseek | zero-shot |                3.21 | 82.1 / 80.7                  |
| deepseek | few-shot  |                2.14 | 80.7 / 85.4                  |
| gemini   | zero-shot |                2.86 | 95.0 / 93.2                  |
| gemini   | few-shot  |                2.14 | 93.6 / 93.9                  |
| llama    | zero-shot |                0    | 100.0 / 100.0                |
| llama    | few-shot  |                0    | 100.0 / 100.0                |
| openai   | zero-shot |                1.79 | 91.8 / 92.1                  |
| openai   | few-shot  |                1.79 | 90.4 / 92.1                  |

