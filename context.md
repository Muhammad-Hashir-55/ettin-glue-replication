# Repository context

## Scope

This repository is a course project that reproduces GLUE results from Weller et al., *Seq vs Seq: An Open Suite of Paired Encoders and Decoders* (arXiv 2507.11412 / ICLR 2026). It fine-tunes released Ettin encoder checkpoints at 17M, 32M and 68M parameters on the eight GLUE tasks, compares the scores with Table 7, and extends the experiment to paired decoders on MNLI. The paper PDF and the finished project report PDF are in the repository root.

`web_dashboard/` contains the FastAPI dashboard for repository metrics and artifacts, an MNLI inference demo backed by retained checkpoints, and a Viva lab with validation-set error analysis and a tokenizer trace. Its setup and configuration are documented in `web_dashboard/README.md`.

## Repository map

- `ettin_glue/`: Python package implementing configuration, data loading, model construction, training, sweeps, metrics, progress tracking, benchmarking, environment checks, and report generation.
- `notebooks/00_setup_and_checks.ipynb`: environment/model checks, optional downloads, offline smoke test, benchmark, and time plan.
- `notebooks/01_run_experiments.ipynb`: background launch/monitor helpers and suggested order for quick, standard, and decoder runs.
- `notebooks/02_analyze_results.ipynb`: result tables, metric-convention comparisons, figures, checks, and compute totals.
- `tests/smoke_test.py`: offline end-to-end test with tiny randomly initialized models and synthetic data. Its scores are not experimental results.
- `checkpoints/`: selected best MNLI encoder checkpoints for 17m/32m/68m plus JSON run metadata. These initialize encoder RTE, MRPC, and STS-B runs.
- `checkpoints_quick/`: analogous checkpoint artifact for the quick 17m run.
- `results/`: primary experiment data, organized as `<arch>-<size>/<task>/<sweep|seeds>/<lr>_s<seed>/result.json`, plus `benchmarks.json` and a generated `report/` snapshot.
- `results_quick/`: reduced 17m sanity-run results and its generated report.
- `results_ep2/`: separate two-epoch SST-2/QNLI experiment results and report; do not mix these into the main results unless deliberately analyzing that variant.
- `logs/`: training and orchestration logs, report-generation logs, and `.run_all.lock` used to prevent concurrent `run_all.sh` jobs.
- `reports/`: report snapshots after individual stages and final reports for `modernbert`, `accuracy`, and `f1` scoring conventions. Each snapshot contains tables/CSVs and plots.
- `2507.11412v2.pdf`: source paper. `Ettin_GLUE_Replication_Report.pdf`: finished written report.
- `report_template.md`: report outline and questions to address.
- `requirements.txt`: Python package requirements.
- `run_all.sh`: sequential resumable orchestration for encoder, epoch-test, and decoder stages; writes logs and report snapshots.
- `web_dashboard/`: FastAPI/Jinja dashboard; reads repository artifacts through paths configured in `web_dashboard/.env`. Its inference view uses retained MNLI `.pt` checkpoints and Hugging Face model assets; its Viva lab evaluates the matched MNLI validation split and displays actual tokenizer output.
- `results.zip`, `reports.zip`, `logs.zip`: packaged copies of the corresponding artifact trees; inspect the live folders as the primary state.
- `.gitignore`: excludes virtual environments, Python caches, checkpoints, results, logs, reports, and notebook checkpoints from normal Git tracking.
- `.agents/`, `.aws/`, and `.codex/`: present as workspace metadata directories; no project source files were found in them.

## Implementation flow

1. `config.py` is the source of model IDs, GLUE task definitions and text columns, paper scores, optimizer constants, profile settings, and run order. Models come from `jhu-clsp/ettin-{encoder|decoder}-{17m|32m|68m}` unless `ETTIN_LOCAL_MODELS` supplies local smoke-test models.
2. `data.py` loads `nyu-mll/glue` or local datasets selected by `GLUE_LOCAL_DIR`, tokenizes, and makes dynamically padded batches. `models.py` builds a ModernBERT sequence-classification head with mean pooling for encoders; decoders use the last non-padding hidden state followed by one linear layer. Encoder RTE/MRPC/STS-B models load the best MNLI weights except for the final classifier.
3. `train.py` runs one model/task/LR/seed job, evaluates after every epoch, keeps the best epoch, and atomically writes `result.json`. It uses AdamW betas `(0.9, 0.98)`, epsilon `1e-6`, custom decoupled weight decay, 6% linear warm-up then decay, bf16 autocast on CUDA, max length 256, and no gradient clipping.
4. `sweep.py` runs five learning rates in the standard/full profiles, then repeats the best setting with configured seeds. Finished result files are skipped on resume. MNLI encoder sweep checkpoints are reduced to a selected `mnli_best.pt` unless all checkpoints are requested. Decoder defaults to MNLI only.
5. `metrics.py` stores task metrics and scores each task using `modernbert`, `accuracy`, or `f1` conventions. Training selection uses `modernbert`: e.g. average of accuracy/F1 for MRPC and QQP, average of matched/mismatched accuracy for MNLI, and Spearman for STS-B.
6. `results.py` loads runs and computes paper comparisons, seed summaries, convention comparisons, and encoder/decoder MNLI comparisons. `report.py` writes Markdown, CSV, LaTeX, and PNG outputs. `progress.py` counts completed jobs. `benchmark.py` measures step time and worst-case memory. `check_env.py` checks CUDA, bf16, tokenizers, model loading, and optional downloads. `utils.py` holds seeding, logging, atomic JSON, version, and duration helpers.

## Experiment profiles and caveats

- `quick`: real data but one learning rate and short schedules; intended as a sanity check.
- `standard`: five learning rates, batch size 32, 256 token maximum, and seed repeats; QNLI is capped at 5 epochs and QQP at 3. Other task epoch counts use the largest paper grid value.
- `full`: largest paper epoch value for every task and three seed repeats per task; expensive.
- The implementation uses one run with the largest epoch schedule and selects its best epoch, rather than running the paper's separate epoch grid values. This is a stated approximation and can affect comparisons.
- The report states the paper's search has 160 configurations per model/task versus five learning-rate runs here, and records fixed weight decay/batch size and chosen seeds as project decisions.
- GLUE data is evaluated on validation splits. MNLI uses matched and mismatched validation; STS-B is regression. Decoder fine-tuning details are an extension chosen by the project, not a specified reproduction of the paper's decoder recipe.

## Current artifact state

The included report describes 198 fine-tuning runs and 46.7 hours of training on an NVIDIA GeForce RTX 4050 Laptop GPU. Its `modernbert` seed-mean GLUE averages are 78.1, 82.2, and 85.8 for 17m, 32m, and 68m, compared with paper averages 79.2, 83.5, and 87.2. The size ordering is reproduced, while the one-point target is narrowly missed. The report highlights CoLA as the largest persistent gap at 32m/68m, and says the paired decoder MNLI extension has encoders ahead at all three sizes. Use the generated reports and raw `result.json` files as the detailed source; snapshots can represent different points in the run sequence.

## Useful commands

Run from the repository root with the project's Python environment active:

```bash
python tests/smoke_test.py
python -m ettin_glue.check_env
python -m ettin_glue.benchmark
python -m ettin_glue.sweep plan --profile standard
python -m ettin_glue.sweep all --sizes 17m --profile standard
python -m ettin_glue.sweep all --arch decoder --sizes 17m 32m 68m --tasks mnli --profile standard
python -m ettin_glue.progress --profile standard
python -m ettin_glue.report
bash run_all.sh
```

`run_all.sh` serializes execution with a lock, can resume completed runs, retries failed stages, and supports `STAGES`, `FORCE=1`, `DRY_RUN=1`, and `REQUIRE_GPU=0`. Avoid launching multiple real training jobs simultaneously on one GPU. For precise CLI options and setup notes, consult `README.md`.
