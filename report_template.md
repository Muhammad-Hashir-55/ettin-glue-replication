# Replicating the GLUE Results of Ettin Encoders: A Reproducibility Study

**Muhammad Hashir Awaiz** (Reg. No. 2023429), **Muhammad Shaheer** (Reg. No. 2023508)

Paper replicated: Weller et al., *Seq vs Seq: An Open Suite of Paired Encoders and Decoders*, ICLR 2026 (arXiv 2507.11412).
Code: `ettin-glue-replication` (fine-tuning script, sweep runner, report tools).

## Abstract
(4 to 6 sentences: what was replicated, how, the main result with numbers, the main difference from the paper.)

## 1. Introduction
* The question the paper asks (matched encoders and decoders, which architecture is better for which task).
* What we replicate: GLUE scores of Ettin-Enc-17m, 32m and 68m, and one extension on MNLI with the paired decoders.
* Success criteria set in the proposal: GLUE average within about 1 point, ordering 17m < 32m < 68m.

## 2. Setup
### 2.1 Models and data
Released checkpoints `jhu-clsp/ettin-encoder-{17m,32m,68m}` and `ettin-decoder-{17m,32m,68m}`. GLUE from `nyu-mll/glue`, validation sets (test labels are not public).

### 2.2 Fine-tuning recipe
Fill in from the README, section 1:
* what is taken from the paper (LR grid, RTE/MRPC/STS-B start from MNLI),
* what is taken from the ModernBERT GLUE code (AdamW betas and eps, decoupled weight decay, 6 % warm-up then linear decay, bf16, length 256, mean pooling),
* what we chose ourselves (fixed weight decay 1e-5 and batch size 32, seeds, epoch caps on QNLI and QQP, decoder last-token pooling with one linear layer).

### 2.3 Reduced search and how it differs from the paper
Table with two columns, paper vs ours (use the table in README section 1). Mention: one run per learning rate at the largest epoch value with the best epoch kept, instead of an epoch grid.

### 2.4 Metrics
Which metric we compare for each task, and why. Use the convention table from the results (the convention closest to the paper).

### 2.5 Hardware and compute
GPU model, total GPU hours (`results/report/all_runs.csv`, column `train_minutes`).

## 3. Results
### 3.1 GLUE replication
Insert `main_table.tex` / the main table. One sentence per model about the GLUE average difference.

### 3.2 Seed variation
Insert the mean ± std table. State which tasks are most seed sensitive.

### 3.3 Learning-rate sensitivity
Insert `lr_sensitivity.png`. Say where the best learning rates are and whether any sit at the edge of the grid.

### 3.4 Extension: encoder versus decoder on MNLI
Insert `mnli_enc_vs_dec.png` and the table. Does every encoder beat its paired decoder? Compare our gaps with the paper's (1.9, 3.0, 3.1 points).

## 4. Analysis
* Which tasks differ most from the paper, and is the gap larger than the seed standard deviation?
* Which differences are explained by our reduced search or the epoch caps?
* Which differences are explained by details the paper does not report (metric, schedule, sequence length, pooling)?
* Did the ordering hold on every task or only on the average?

## 5. Lessons about reproducing the paper
* What was missing from the paper and how we filled it in (optimizer, schedule, length, metric, decoder fine-tuning, seeds).
* What helped: public checkpoints, the ModernBERT code, the stated search grid.
* What we would do with more compute: full 160-run grid, more seeds on MNLI and QQP, the 150m and 400m models.

## 6. Limitations
* Validation-set selection (best epoch and best learning rate chosen on the reported set; the paper does the same).
* Best-of-sweep scores are optimistic; seed means are the honest estimate.
* Epoch handling and the two epoch caps (README section 1.2 and 1.3).
* One MNLI checkpoint is shared by all seeds of RTE, MRPC and STS-B.
* Decoder fine-tuning is our own design.

## References
* O. Weller, K. Ricci, M. Marone, A. Chaffin, D. Lawrie, B. Van Durme. Seq vs Seq: An Open Suite of Paired Encoders and Decoders. ICLR 2026. arXiv:2507.11412.
* B. Warner et al. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT). 2024. (source of the GLUE evaluation code)
* A. Wang et al. GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding. 2018.
