# LLM outputs (three runs)

30 JSONL files: 5 LLMs (`openai`, `gemini`, `claude`, `deepseek`, `llama`) × 2 modes (`zs` = zero-shot, `fs` = few-shot) × 3 runs.
File name: `<llm>__<zs|fs>__run<1|2|3>.jsonl`. Each file has 280 records, one per flaky test of FlakeBench, and every record parsed (`parse_ok` = true).

Fields of a record:

| Field | Meaning |
|---|---|
| `key` | `fold|project|test`; join key with `data/flakylens_predictions.csv` (`fold|project|test_name`) |
| `fold`, `project`, `test` | test identity in FlakeBench / FlakyLens folds |
| `llm`, `model`, `mode`, `run` | short name, model ID, prompting mode, run number |
| `prompt` | prompt hash (zero-shot `69530b28`, few-shot `769ec363`) |
| `ts` | Unix time (seconds) of the response |
| `ranking` | up to three labels, most likely first; only the first is used in the paper |
| `reason` | the model's one-sentence reason (not used by the correction rule) |
| `parse_ok` | whether the response was parsed into at least one valid label |

Record order differs between files; join on `key`.

## Other files

- `MANIFEST.csv`: for each file, the model ID in the records, number of records, time span of the queries, prompt hash, source file, SHA-256 of the source and of the released file, and the change made.
- `meta_runner__*.json`: configuration written by the runner at the end of each session.

## Provenance of the runs

| Run | OpenAI, Gemini, Claude | DeepSeek | Llama |
|---|---|---|---|
| 1 | 2026-11-08 | 2026-11-12 | 2026-11-12 |
| 2 | 2026-11-18 | 2026-11-18 | 2026-11-18 |
| 3 | 2026-11-18 | 2026-11-18 | 2026-11-18 |

- Run 1 files of the API models are byte-identical copies of the original output. In runs 2 and 3, only the `run` field was rewritten to match the file name (the original API files recorded `run` = 1; the Llama files recorded 1 and 2). No other field was changed.
- A first Llama attempt failed for every record because of a `transformers` API change and is not used. Run 1 of Llama comes from the corrected run of 2026-11-12.
- Llama uses greedy decoding: its labels and rankings are identical in all three runs.
- DeepSeek: all records carry `model: deepseek-flash`. `meta_runner__run1_api.json` lists `DeepSeek-V4.1-Flash-1017`, the setting of the 2026-11-08 session, but DeepSeek run 1 was queried on 2026-11-12 with `deepseek-flash`.
