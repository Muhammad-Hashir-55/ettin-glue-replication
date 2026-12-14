# Replicating the GLUE results of "Seq vs Seq" (Ettin)

Group project: Muhammad Hashir Awaiz (2023429) and Muhammad Shaheer (2023508).
Paper: *Seq vs Seq: An Open Suite of Paired Encoders and Decoders* (Weller et al., ICLR 2026), arXiv 2507.11412.

This folder is a complete, tested implementation of the plan in your proposal. You fine-tune the released
`ettin-encoder-17m / 32m / 68m` checkpoints on the eight GLUE tasks, compare with the paper's Table 7, and (extension)
fine-tune the paired decoders on MNLI.

```
ettin-glue-replication/
├── README.md                    this guide
├── 2507.11412v2.pdf             source research paper
├── report_template.md           skeleton for the written report
├── Ettin_GLUE_Replication_Report.pdf  finished project report
├── context.md                   repository map and experiment context
├── requirements.txt
├── ettin_glue/                  the code
│   ├── config.py                tasks, paper numbers, run profiles (quick, standard, full)
│   ├── data.py                  GLUE loading, tokenising, batching
│   ├── models.py                encoder classifier, decoder last-token classifier, MNLI initialisation
│   ├── train.py                 one fine-tuning run (optimizer, schedule, evaluation per epoch)
│   ├── sweep.py                 runs the learning-rate sweep and the seed stage, with resume
│   ├── metrics.py               GLUE metrics and the three scoring conventions
│   ├── results.py, report.py    tables, comparison with the paper, figures
│   ├── check_env.py, benchmark.py, progress.py
├── notebooks/
│   ├── 00_setup_and_checks.ipynb
│   ├── 01_run_experiments.ipynb
│   └── 02_analyze_results.ipynb
├── run_all.sh                   runs all remaining stages unattended (see section 4)
├── tests/smoke_test.py          offline test of the whole pipeline on tiny fake models
├── web_dashboard/               FastAPI dashboard for results, artifacts, MNLI inference and viva evidence
├── results/                     one result.json per finished run (created while running)
├── logs.zip / results.zip       packaged run logs and result JSON files
└── reports.zip                  packaged report snapshots and plots
```

---------------------------------------------------------------------------------------------------

## 1. What exactly is replicated

| | Paper (appendix) | This project |
|---|---|---|
| Models | Ettin encoders 17m to 1b | 17m, 32m, 68m (released checkpoints, no pretraining) |
| Tasks | 8 GLUE tasks, validation sets | same |
| Learning rate | {1e-5, 3e-5, 5e-5, 8e-5, 1e-4} | same 5 values |
| Weight decay | {1e-6, 5e-6, 8e-6, 1e-5} | fixed 1e-5 |
| Batch size | {16, 32} | fixed 32 |
| Epochs | grid {1,2,3,4} (MNLI, SST-2, RTE) or {2,5,10,12} (others) | one run with the largest value, best epoch kept (see 1.2) |
| Search size | 160 runs per model, best score per task reported | 5 runs per task, best reported, then seed repeats |
| RTE, MRPC, STS-B | start from the best MNLI checkpoint | same |
| Seeds | not reported | 3 seeds on the best setting (1 for MNLI and QQP by default) |

### 1.1 Settings the paper does not give (we copied them from the ModernBERT GLUE code the paper says it re-uses)
I read the code in `AnswerDotAI/ModernBERT` (`glue.py`, `src/evals/glue_jobs.py`, the GLUE yaml):

* Optimizer: AdamW, betas (0.9, 0.98), eps 1e-6.
* **Decoupled weight decay** (MosaicML `DecoupledAdamW`): each step every weight is multiplied by `1 - wd * lr_t / lr_peak`.
  It is not scaled by the learning rate itself. This is why 1e-5 is a sensible value. PyTorch's `AdamW` would multiply by
  `lr * wd` (about 5e-10), which does nothing. `train.py` implements the decoupled version.
* Schedule: linear warm-up for 6 % of the steps, then linear decay to 0.
* bf16 mixed precision, maximum length 256, no gradient clipping.
* Pooling: mean pooling (the Ettin config says `classifier_pooling: mean`), then dense + GELU + norm head and a linear layer.
* MNLI initialisation: the ModernBERT code loads the MNLI checkpoint and ignores only `classifier*`. We do the same: all weights
  are copied except the final linear layer.
* Metrics: the ModernBERT code **averages every metric a task reports** (MRPC = mean of accuracy and F1, QQP the same,
  MNLI = mean of matched and mismatched accuracy, STS-B = Spearman, CoLA = Matthews). The paper does not say which it used.
  We store every metric and compare three conventions in the report (`modernbert`, `accuracy`, `f1`).

### 1.2 One difference from your proposal text you should know about
The proposal says epochs are "up to 4 / up to 12". In the paper the epoch count is a **grid value**: each epoch value is a
separate run with its own learning-rate decay. Our plan (one run at the largest value, pick the best epoch) is a cheaper
approximation. A run stopped at epoch 5 of 12 has not finished decaying its learning rate, so it can score slightly lower than a
dedicated 5-epoch run. Write this in the report as a limitation. If time allows, you can add grid values for the small tasks:
`--epochs cola=5` runs a separate 5-epoch schedule (use a different `--results-dir` so results do not mix).

### 1.3 Two epoch caps in the `standard` profile
QQP (364k examples) and QNLI (105k) with 12 epochs and 5 learning rates would take days. `standard` uses QNLI 5 epochs and QQP 3 epochs.
A schedule that decays over fewer epochs is a legitimate paper-grid-style choice, but it is a deviation, so list it in the report.
The `full` profile removes every cap.

---------------------------------------------------------------------------------------------------

## 2. Setup

Commands for Linux (Linux Mint, Ubuntu). Python 3.10 or newer.

```bash
# 1. NVIDIA driver (Linux Mint: Driver Manager). Check that this prints your GPU:
nvidia-smi

# 2. Project environment
cd ettin-glue-replication
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 3. PyTorch with CUDA: copy the command for your CUDA version from https://pytorch.org/get-started/locally/
#    (typically: pip install torch --index-url https://download.pytorch.org/whl/cu124 )
pip install torch

# 4. Everything else
pip install -r requirements.txt

# 5. Is CUDA visible?
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Tested here with Python 3.13, torch 2.15, transformers 5.24, datasets 5.2, and the smoke test also passes on transformers 5.27
(Python 3.12). The code uses only stable APIs, and the decoders need transformers 4.54 or newer.

**GPU memory.** The proposal assumed a 12 GB GPU. A laptop RTX 4050 has 6 GB (about 5.6 GB usable), so the benchmark below also
measures the worst case (a full batch of 32 examples with 256 tokens each, plus the optimizer, plus an evaluation batch of 128).
Real batches are shorter than that, so if the worst case fits, the long runs will not hit an out-of-memory error.

---------------------------------------------------------------------------------------------------

## 3. Verify everything before the long runs

```bash
# (a) Does the pipeline work? Offline, tiny fake models, 2 to 4 minutes, CPU is fine.
python tests/smoke_test.py          # must end with: ALL SMOKE TESTS PASSED

# (b) GPU, bf16, tokenizers, one real training step on ettin-encoder-17m
python -m ettin_glue.check_env

# (c) Download all 6 models and 8 GLUE tasks once (about 1 GB)
python -m ettin_glue.check_env --download
```

**Read the tokenizer lines in (b).** Sentence pairs must show a separator token between the two sentences, for both the encoder
and the decoder. If the decoder tokenizer shows no separator, tell me; I will add one before the decoder runs.

Then measure speed and get the time plan:

```bash
python -m ettin_glue.benchmark                       # all 3 encoder sizes: worst-case memory test, then ms per training step
python -m ettin_glue.sweep plan --profile standard   # hours per task and per model
```

For each size the benchmark prints two lines. The first is the worst-case memory (`ok` below 85% of your GPU memory, `TIGHT` above).
The second is the speed in ms per step. If a size says `OUT OF MEMORY` or `TIGHT`, lower `batch_size` in `ettin_glue/config.py`
(`Profile.batch_size`, for example 32 to 16) and run the benchmark again before starting any long job.
Use `--skip-memory-test` to skip the first line. For the decoders: `python -m ettin_glue.benchmark --arch decoder`.

Rough rule: the `standard` profile is about **754,000 training steps per model** (575k for the sweep, 179k for the seeds).
Hours per model = 754,000 x (ms per step) / 3,600,000. At 25 ms per step that is about 5 hours, at 60 ms about 12.5 hours.
Use your own benchmark number, not my guess. The decoder extension adds 294,000 steps per size.

---------------------------------------------------------------------------------------------------

## 4. Run

Use `tmux` so that a closed terminal does not stop the job (`sudo apt install tmux`, then `tmux new -s ettin`, detach with
`Ctrl+b d`, come back with `tmux attach -t ettin`).

Finished runs are saved one by one and **skipped when you start again**, so you can stop with Ctrl+C at any time.
Do not run two jobs on the GPU at the same time.

### Step 1: quick profile on 17m (about an hour)
Real data, one learning rate, few epochs. Confirms that the real pipeline works and gives rough scores. It uses separate folders.

```bash
python -m ettin_glue.sweep all --sizes 17m --profile quick --results-dir results_quick --ckpt-dir checkpoints_quick
```

Expect scores a few points below the paper's 17m row (paper: SST-2 91.2, MNLI 79.5), because this profile uses one learning rate
and short schedules. If a score is near chance (MNLI about 33 to 35, SST-2 about 50, CoLA about 0), something is wrong: see Troubleshooting.

### Step 2: the real runs, one model at a time

```bash
python -m ettin_glue.sweep all --sizes 17m --profile standard 2>&1 | tee logs/17m.log
python -m ettin_glue.sweep all --sizes 32m --profile standard 2>&1 | tee logs/32m.log
python -m ettin_glue.sweep all --sizes 68m --profile standard 2>&1 | tee logs/68m.log
```

`all` = stage 1 (learning-rate sweep) then stage 2 (seeds). Order inside a model: CoLA, MNLI, RTE, MRPC, STS-B, SST-2, QNLI, QQP.
MNLI comes early because RTE, MRPC and STS-B start from its best checkpoint (saved to `checkpoints/encoder-<size>/mnli_best.pt`).
You can run the stages separately with `sweep` and `seeds`.

After 17m finishes, look at the results (section 5) **before** starting 32m. If 17m is far from the paper, fix the cause first.

Useful options:

```bash
--lrs 3e-5 5e-5 1e-4            # fewer learning rates
--epochs qqp=2 qnli=3           # shorter schedules for the biggest tasks
--n-seeds 2                     # seeds in stage 2 (overrides the profile)
--tasks cola rte mrpc           # only some tasks
--max-train 20000               # debugging: use only the first N training examples
--attn sdpa                     # force PyTorch attention if flash attention gives trouble
```

### Step 3: extension, decoders on MNLI

```bash
python -m ettin_glue.sweep all --arch decoder --sizes 17m 32m 68m --tasks mnli --profile standard 2>&1 | tee logs/decoders.log
# if you have time for three seeds:
python -m ettin_glue.sweep seeds --arch decoder --sizes 17m 32m 68m --tasks mnli --n-seeds 3
```

The decoder uses the Ettin decoder backbone, the hidden state of the last real token, and one linear layer. This is the choice
from the proposal. The paper does not describe its own decoder fine-tuning, so state this in the report.

### All remaining stages in one go: `run_all.sh`

Instead of typing the commands of steps 2 and 3 yourself, `run_all.sh` runs them one after another (never two jobs on the GPU),
keeps the laptop awake, retries a crashed stage up to 3 times, and writes a separate log and a report snapshot for every stage:

```bash
tmux new -s ettin
cd <project folder>
bash run_all.sh                      # or: STAGES="enc32 enc68" bash run_all.sh
```

Stages, in order: `enc17`, `epochtest` (10 minutes, SST-2 and QNLI with 2-epoch schedules, into `results_ep2/`), `enc32`,
`enc68`, `dec17`, `dec32`, `dec68`. A stage whose results are already complete is skipped (the log says `SKIP`), a half finished
one only does its missing runs, and a deleted one is rebuilt. `FORCE=1 bash run_all.sh` does not skip complete stages.
Folders it creates:

```
logs/run_all.log              one line per stage start / end / failure, and a progress table after every stage
logs/<stage>/run.log          full output of each stage (for example logs/encoder-32m/run.log)
results/<arch>-<size>/        one folder per model, written by the code; finished runs are skipped on restart
reports/after_<stage>/        tables, figures and csv after every stage
reports/final_modernbert/     final report (also final_accuracy and final_f1 for the other two scoring conventions)
```

Stop with Ctrl+C at any time and start the same command again later: nothing finished is repeated.
`DRY_RUN=1 bash run_all.sh` prints the commands without running them.

### Watching progress

```bash
python -m ettin_glue.progress --profile standard            # table of done/expected runs
python -m ettin_glue.progress --profile standard --arch decoder --tasks mnli
tail -f logs/17m.log
```

The notebooks `01_run_experiments.ipynb` (launch and monitor in the background) and `00_setup_and_checks.ipynb` do the same
things if you prefer Jupyter: `jupyter lab`.

---------------------------------------------------------------------------------------------------

## 5. Results and report

```bash
python -m ettin_glue.report                      # writes results/report/
python -m ettin_glue.report --convention accuracy
```

or open `notebooks/02_analyze_results.ipynb` (it works on partial results). Output in `results/report/`:

* `tables.md`: main table (paper, our best-of-sweep, our mean ± std over seeds), GLUE average under three metric conventions,
  the proposal's two success checks (average within 1 point, ordering 17m < 32m < 68m), encoder vs decoder on MNLI
* `main_table.tex`: the same main table as LaTeX
* `ours_vs_paper.png`, `lr_sensitivity.png`, `learning_curves.png`, `mnli_enc_vs_dec.png`
* CSV files with every run, so you can make your own plots

`report_template.md` is a skeleton for the written report with the questions it should answer.

---------------------------------------------------------------------------------------------------

## 6. Web dashboard

The optional FastAPI dashboard presents the experiment outputs and provides a live MNLI demo. It reads the existing repository folders in place, including nested results, report snapshots, logs, and checkpoints.

From the repository root, install the dashboard dependencies and start it:

```bash
python -m pip install -r web_dashboard/requirements.txt
python web_dashboard/run.py
```

Open <http://127.0.0.1:8000>. The default server listens on localhost. Set `HOST`, `PORT`, or `DEBUG` in the environment or `web_dashboard/.env` to change the local server settings. Dashboard artifact paths are configured in `web_dashboard/.env` and default to the corresponding repository folders (`results/`, `results_quick/`, `results_ep2/`, `reports/`, `logs/`, `checkpoints/`, and `checkpoints_quick/`). Relative paths are rooted at the repository, so the checkout can be moved.

Dashboard pages cover the overview, results, figures and reports, model comparison, run explorer, artifact browser, MNLI inference, and the interactive model-size game. The **Viva lab** includes:

* **Error analysis:** evaluates a selected retained MNLI encoder checkpoint on all 9,815 examples in `validation_matched`; shows accuracy, a confusion matrix, and real misclassified examples with predicted-label probabilities. It does not use the hidden test set. The first run loads the model and GLUE data and may take a while; results are cached until the server restarts.
* **Preprocessing trace:** applies the selected Ettin tokenizer to a premise/hypothesis pair and displays the actual tokens, IDs, attention mask, sequence shape, and truncation status. Training dynamically pads sequences in each batch after tokenization.

MNLI inference uses retained `.pt` weights and the matching result metadata. Checkpoint directories are excluded from Git by `.gitignore`, so copy the checkpoint files to the configured location before expecting inference to work. Transformers also needs the model configuration, tokenizer, and base model files from Hugging Face on first load (or from its local cache). The Viva error analysis additionally needs the GLUE dataset package and dataset data; these are included in the dashboard requirements and can be cached locally.

### How to read your results
* Compare each gap to the **seed standard deviation**. CoLA, MRPC and RTE are small and noisy; a gap of 2 to 3 points there is normal.
* The **convention table** shows which metric choice puts your GLUE average closest to the paper. State that choice in the report.
* A best learning rate at the edge of the grid (1e-5 or 1e-4) means the optimum may lie outside the grid.
* The best-of-sweep row is optimistic (best epoch and best LR are picked on the same validation set). The paper does the same,
  so it is comparable to the paper. The seed mean is the honest number.

---------------------------------------------------------------------------------------------------

## 7. Troubleshooting

| Problem | What to do |
|---|---|
| `CUDA out of memory` | Run `python -m ettin_glue.benchmark` first: it measures the worst case on your GPU. Close other GPU programs (a browser with hardware acceleration can take 1 GB), and lower `Profile.batch_size` in `config.py` (32 to 16). Finished runs are kept, so just start the same command again. |
| `torch.cuda.is_available()` is False | Install the NVIDIA driver, reboot, reinstall torch from the CUDA index (section 2). |
| bf16 warning in `check_env` | Your GPU is older than the RTX 30 series. Training still works but is slower; tell me and I will add an fp16 option. |
| Scores near chance on the quick profile | Check the tokenizer lines (pair separator), that `nvidia-smi` shows the GPU being used, and that the loss decreases in the log. |
| `torch.compile` or Triton messages | The code turns off ModernBERT's built-in compile. Add `--attn sdpa` if flash-attn causes errors. |
| Downloads fail or are slow | Run `check_env --download` once while online; afterwards `export HF_HUB_OFFLINE=1`. |
| Training is slower than the plan | Thermal throttling on laptops: keep it plugged in, set the power profile to performance, raise the fan curve, use a cooling pad. |
| The laptop sleeps during a run | Disable suspend while plugged in (Linux Mint: Power Management), or use `systemd-inhibit --what=sleep python -m ettin_glue.sweep ...`. |
| A run is stuck at "result exists but checkpoint is missing" | You deleted the MNLI checkpoint. The run is repeated automatically. Use `--keep-all-ckpts` to keep every MNLI checkpoint. |
| You want to start a part again | Delete its folder under `results/<arch>-<size>/<task>/`, then start the same command. |

---------------------------------------------------------------------------------------------------

## 8. How the code is tested

`tests/smoke_test.py` builds tiny random ModernBERT encoders and decoders, a tiny tokenizer and synthetic data for all 8 tasks, then
checks: schedule shape, metric formulas, the decoder's last-token pooling with padding, the MNLI-first dependency (RTE starts from
the MNLI checkpoint, extra checkpoints are cleaned up), resume, the seed stage, the decoder extension, that the models really learn
(classification, the regression head, the decoder), the time plan and every report file.
It does not prove the real scores. Only the real runs do that.

## 9. Where each fact comes from

* Search grid, epoch grid, 160 runs, MNLI initialisation, and the paper's scores: arXiv 2507.11412 (appendix on GLUE, Table 7 and the MNLI table).  The paper PDF is included in this repo as `2507.11412v2.pdf`.
* Optimizer, schedule, max length, precision, metrics, how MNLI weights are loaded: the ModernBERT GLUE code (`github.com/AnswerDotAI/ModernBERT`).
* Decoupled weight decay formula: MosaicML `composer/optim/decoupled_weight_decay.py`.
* Mean pooling and the classifier head settings: the Ettin model config on Hugging Face and the ModernBERT training yaml.
* Not in any source and chosen by us: seeds, the exact seed list, decoder fine-tuning details, the two epoch caps in `standard`.
