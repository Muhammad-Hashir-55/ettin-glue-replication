# Ettin GLUE dashboard

FastAPI dashboard for the experiment results and artifacts in the repository. It reads the configured folders in place; it does not copy or move them into `web_dashboard/`.

## Run locally

From the repository root, install the dashboard dependencies and start the server:

```bash
python -m pip install -r web_dashboard/requirements.txt
python web_dashboard/run.py
```

Open <http://127.0.0.1:8000>. The default host is loopback, debug/reload is off, and `run.py` works regardless of the current working directory. Set `HOST`, `PORT`, or `DEBUG` in the environment or `web_dashboard/.env` to override the defaults. For access from another machine, bind to an externally reachable host and configure network access appropriately.

## Pages

- **Overview** summarizes the available runs, retained checkpoints, and repository status.
- **Results** and **Model comparison** present metrics collected from the run result files.
- **Figures & Reports** displays report snapshots and their figures and tables.
- **Run explorer** lets you filter and inspect individual runs.
- **Artifacts** browses and serves files from the configured results, reports, logs, and checkpoint locations, including nested folders.
- **MNLI demo** runs inference with the selected MNLI checkpoint.
- **Viva lab** has two evidence tabs: a fresh error analysis over MNLI `validation_matched` (confusion matrix and real misclassified examples), and a tokenization trace showing actual token IDs and attention masks for an input pair.
- **Game** compares scores across model sizes using the available run metrics. Its session state is held in server memory and resets when the process restarts.

## Artifact locations

`web_dashboard/.env` sets paths relative to the repository root by default. Absolute paths are also supported.

| Setting | Default |
| --- | --- |
| `ETTIN_GLUE_ROOT` | `.` |
| `ETTIN_RESULTS_DIR` | `results` |
| `ETTIN_QUICK_RESULTS_DIR` | `results_quick` |
| `ETTIN_EPOCH_RESULTS_DIR` | `results_ep2` |
| `ETTIN_REPORTS_DIR` | `reports` |
| `ETTIN_LOGS_DIR` | `logs` |
| `ETTIN_CHECKPOINT_DIR` | `checkpoints` |
| `ETTIN_QUICK_CHECKPOINT_DIR` | `checkpoints_quick` |
| `ETTIN_PAPER_PDF` | `2507.11412v2.pdf` |
| `ETTIN_PROJECT_REPORT_PDF` | `Ettin_GLUE_Replication_Report.pdf` |

For example, a result can live at `results/encoder-17m/mnli/sweep/<run>/result.json`, with report snapshots and logs nested under their respective directories. Keep the expected directory structure when deploying or point the settings above at the corresponding artifact directories. Missing directories or files simply will not appear in the dashboard.

## Metrics and inference

The comparison uses the project's `modernbert` convention, including averaged metrics for MRPC, QQP, and MNLI, and sample standard deviation across seed runs. A GLUE average is shown only when all eight task scores are available.

The experiment retains selected MNLI encoder weights; most other result files contain metrics only. The inference page can therefore run only for task/model combinations with an actual saved checkpoint. It loads the checkpoint path recorded in the best matching result and caches the loaded model for the lifetime of the server process. The MNLI demo uses the retained MNLI weights from this repository; it does not use a deployed inference service. Transformers still fetches the model configuration, tokenizer, and base model files named in the result metadata from Hugging Face unless those files are already cached locally. Internet access (or a populated Hugging Face cache) is required on first load.

The dashboard may expose downloadable checkpoints, logs, reports, and other files through its Artifacts page. Before deploying publicly, include only files you intend to share and check the configured artifact directories for sensitive data or machine-specific paths.

The Viva lab's error analysis evaluates the selected retained checkpoint over the full 9,815-example MNLI matched validation split and caches the result in memory until the server restarts. The first run downloads/caches the dataset and may take a while. It requires the `datasets` package and Hugging Face access (or a populated local cache). It reports the official validation split, never the hidden test split. The preprocessing tab tokenizes an entered pair with the selected Ettin tokenizer using the training limit of 256 tokens; it shows the unpadded example, because training adds dynamic batch padding in the collator.
