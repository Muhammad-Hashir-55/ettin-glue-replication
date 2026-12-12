"""Offline end-to-end test of the whole pipeline on tiny random models and synthetic data.

    python tests/smoke_test.py

It needs no internet and no GPU (takes about 1 to 3 minutes on a laptop CPU).  It builds
  * a tiny tokenizer, tiny random "Ettin" encoders and decoders (named 17m and 32m),
  * synthetic data for all 8 GLUE tasks,
then runs: learning-rate sweep (MNLI first, then RTE/MRPC/STS-B from the MNLI checkpoint),
seed stage, decoder extension on MNLI, and the report.
The scores are meaningless.  The point is that every code path runs and the files come out right.
"""
from __future__ import annotations

import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

N_WORDS = 40
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def make_tokenizer(path: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(SPECIAL + [f"w{i}" for i in range(N_WORDS)])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]", eos_token="[SEP]", bos_token="[CLS]")
    fast.save_pretrained(path)
    return len(vocab)


def tiny_models(root: Path, vocab_size: int):
    from transformers import ModernBertConfig, ModernBertDecoderConfig, ModernBertDecoderForCausalLM, ModernBertForMaskedLM

    common = dict(vocab_size=vocab_size, intermediate_size=64, num_hidden_layers=2, max_position_embeddings=256,
                  pad_token_id=0, bos_token_id=2, eos_token_id=3, cls_token_id=2, sep_token_id=3, local_attention=8)
    for size, hidden, heads in (("17m", 32, 2), ("32m", 48, 4)):
        d = root / f"encoder-{size}"
        make_tokenizer(d)
        ModernBertForMaskedLM(ModernBertConfig(hidden_size=hidden, num_attention_heads=heads, classifier_pooling="mean",
                                               **common)).save_pretrained(d)
        d = root / f"decoder-{size}"
        make_tokenizer(d)
        ModernBertDecoderForCausalLM(ModernBertDecoderConfig(hidden_size=hidden, num_attention_heads=heads,
                                                             **common)).save_pretrained(d)


def synthetic_glue(root: Path, seed: int = 0):
    from datasets import Dataset, DatasetDict

    rng = random.Random(seed)

    def sent():
        return [f"w{rng.randrange(N_WORDS)}" for _ in range(rng.randint(4, 10))]

    def make(task, n):
        rows = []
        for i in range(n):
            a, b = sent(), sent()
            if task in ("cola", "sst2"):
                lab = int(("w1" in a) if task == "cola" else sum(int(w[1:]) < 20 for w in a) > len(a) / 2)
                rows.append({"sentence": " ".join(a), "label": lab, "idx": i})
            else:
                overlap = len(set(a) & set(b))
                if task == "stsb":
                    lab = min(5.0, overlap * 1.25)
                elif task == "mnli":
                    lab = (len(a) + len(b)) % 3
                else:
                    lab = int(overlap >= 2)
                keys = {"mnli": ("premise", "hypothesis"), "qqp": ("question1", "question2"),
                        "qnli": ("question", "sentence")}.get(task, ("sentence1", "sentence2"))
                rows.append({keys[0]: " ".join(a), keys[1]: " ".join(b), "label": lab, "idx": i})
        return Dataset.from_list(rows)

    for task in ("cola", "sst2", "mrpc", "stsb", "qqp", "mnli", "qnli", "rte"):
        splits = {"train": make(task, 160)}
        if task == "mnli":
            splits["validation_matched"] = make(task, 64)
            splits["validation_mismatched"] = make(task, 64)
        else:
            splits["validation"] = make(task, 64)
        DatasetDict(splits).save_to_disk(str(root / task))


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  ok: {msg}")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ettin_smoke_"))
    keep = os.environ.get("SMOKE_KEEP")
    out = Path(os.environ.get("SMOKE_RESULTS", tmp / "results"))
    try:
        models_dir, glue_dir, ckpt_dir = tmp / "models", tmp / "glue", tmp / "ckpt"
        models_dir.mkdir()
        glue_dir.mkdir()
        os.environ["ETTIN_LOCAL_MODELS"] = str(models_dir)
        os.environ["GLUE_LOCAL_DIR"] = str(glue_dir)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        print("1. building tiny tokenizer, models and data ...")
        torch.manual_seed(0)
        vocab = make_tokenizer(tmp / "_tok")
        tiny_models(models_dir, vocab)
        synthetic_glue(glue_dir)

        from ettin_glue import report, sweep
        from ettin_glue.config import TASKS
        from ettin_glue.metrics import compute_task_metrics
        from ettin_glue.results import checks, encoder_vs_decoder_mnli, load_runs
        from ettin_glue.train import lr_multiplier

        print("2. unit checks ...")
        check(lr_multiplier(0, 10, 100) == 0.0 and abs(lr_multiplier(10, 10, 100) - 1.0) < 1e-9
              and lr_multiplier(100, 10, 100) == 0.0, "learning-rate schedule: warm-up, peak, decay to zero")
        import numpy as np
        m = compute_task_metrics("mrpc", {"": (np.array([[2, 0], [0, 2], [2, 0], [0, 2]]), np.array([0, 1, 1, 1]))})
        check(abs(m["acc"] - 75.0) < 1e-6 and abs(m["f1"] - 80.0) < 1e-6, "MRPC accuracy and F1 formulas")
        m = compute_task_metrics("cola", {"": (np.array([[2, 0], [0, 2], [2, 0], [0, 2]]), np.array([0, 1, 0, 1]))})
        check(abs(m["mcc"] - 100.0) < 1e-6, "CoLA Matthews correlation")
        m = compute_task_metrics("stsb", {"": (np.array([1.0, 2.0, 3.0]), np.array([0.5, 2.5, 4.0]))})
        check(abs(m["pearson"] - 100 * np.corrcoef([1, 2, 3], [0.5, 2.5, 4.0])[0, 1]) < 1e-6 and abs(m["spearman"] - 100) < 1e-6,
              "STS-B Pearson and Spearman")

        print("3. decoder pooling picks the last real token ...")
        from ettin_glue.config import model_id
        from ettin_glue.models import build_model
        dec = build_model("decoder", "17m", 3).eval()
        ids = torch.tensor([[2, 10, 11, 3, 0, 0], [2, 12, 3, 0, 0, 0]])
        mask = (ids != 0).long()
        with torch.no_grad():
            a = dec(ids, mask)
            # the same two sequences without any padding must give the same logits
            b0 = dec(ids[:1, :4], mask[:1, :4])
            b1 = dec(ids[1:, :3], mask[1:, :3])
        check(torch.allclose(a[0], b0[0], atol=1e-5) and torch.allclose(a[1], b1[0], atol=1e-5),
              "right padding does not change decoder logits (last real token is used)")

        print("4. encoder stage 1 + 2 on 17m and 32m (MNLI first, then RTE/MRPC/STS-B from the MNLI checkpoint) ...")
        common = ["--profile", "smoke", "--results-dir", str(out), "--ckpt-dir", str(ckpt_dir), "--device", "cpu", "--workers", "0"]
        sweep.main(["all", "--arch", "encoder", "--sizes", "17m", "32m"] + common)

        df = load_runs(out)
        check(set(df[df.arch == "encoder"].task) == set(TASKS), "all 8 tasks produced results")
        n_sweep = len(df[(df.arch == "encoder") & (df.stage == "sweep")])
        check(n_sweep == 2 * 8 * 2, f"sweep runs: 2 sizes x 8 tasks x 2 learning rates = {n_sweep}")
        n_seed = len(df[(df.arch == "encoder") & (df.stage == "seeds")])
        check(n_seed == 2 * 8 * 2, f"seed runs: 2 sizes x 8 tasks x 2 seeds = {n_seed}")
        for size in ("17m", "32m"):
            check((ckpt_dir / f"encoder-{size}" / "mnli_best.pt").exists(), f"MNLI best checkpoint exists for {size}")
            check(not list((ckpt_dir / f"encoder-{size}").glob("mnli_lr*.pt")), f"extra MNLI checkpoints cleaned up for {size}")
        rte = df[(df.task == "rte") & (df.stage == "sweep")].iloc[0]
        from ettin_glue.utils import read_json
        r = read_json(rte["_path"])
        check(r["spec"]["init_ckpt"] and r["spec"]["init_ckpt"].endswith("mnli_best.pt"), "RTE run was initialised from the MNLI checkpoint")

        print("5. resume: running the same command again must skip everything ...")
        import time
        t0 = time.time()
        sweep.main(["all", "--arch", "encoder", "--sizes", "17m"] + common)
        check(time.time() - t0 < 20, f"second pass finished in {time.time() - t0:.1f}s (all runs skipped)")

        print("6. decoder extension on MNLI ...")
        sweep.main(["all", "--arch", "decoder", "--sizes", "17m", "32m", "--tasks", "mnli"] + common)
        df = load_runs(out)
        check(len(df[(df.arch == "decoder") & (df.task == "mnli")]) == 2 * (2 + 2), "decoder MNLI runs present")
        t = encoder_vs_decoder_mnli(df)
        check("ours_decoder" in t.columns and "ours_encoder" in t.columns, "encoder vs decoder MNLI table builds")

        print("6b. learnability: the models must really learn (classification, regression head, decoder) ...")
        learn = tmp / "learn"
        lcommon = ["--profile", "smoke", "--results-dir", str(learn), "--ckpt-dir", str(ckpt_dir), "--device", "cpu",
                   "--workers", "0", "--lrs", "1e-3"]
        sweep.main(["sweep", "--arch", "encoder", "--sizes", "17m", "--tasks", "cola", "stsb", "--epochs", "cola=25", "stsb=25"] + lcommon)
        sweep.main(["sweep", "--arch", "decoder", "--sizes", "17m", "--tasks", "cola", "--epochs", "cola=25"] + lcommon)
        ldf = load_runs(learn)
        g = lambda arch, task, col: float(ldf[(ldf.arch == arch) & (ldf.task == task)][col].iloc[0])  # noqa: E731
        print(f"     encoder CoLA MCC {g('encoder', 'cola', 'm_mcc'):.1f}, encoder STS-B Spearman "
              f"{g('encoder', 'stsb', 'm_spearman'):.1f}, decoder CoLA MCC {g('decoder', 'cola', 'm_mcc'):.1f}")
        check(g("encoder", "cola", "m_mcc") > 50, "encoder learns the synthetic CoLA rule (MCC > 50)")
        from ettin_glue.utils import read_json as _rj
        hist = _rj(ldf[(ldf.arch == "encoder") & (ldf.task == "stsb")]["_path"].iloc[0])["history"]
        check(hist[-1]["train_loss"] < 0.5 * hist[0]["train_loss"],
              f"STS-B regression training loss falls by more than half ({hist[0]['train_loss']:.2f} -> {hist[-1]['train_loss']:.2f})")
        check(g("encoder", "stsb", "m_spearman") > 15, "STS-B validation Spearman is clearly positive (> 15; the synthetic signal is weak)")
        check(g("decoder", "cola", "m_mcc") > 30, "decoder with last-token pooling learns (MCC > 30)")

        print("7. plan output ...")
        sweep.main(["plan", "--profile", "standard", "--sizes", "17m", "--results-dir", str(out)])

        print("8. report ...")
        res = report.make_report(out, out / "report")
        for name in ("tables.md", "main_table.csv", "main_table.tex", "ours_vs_paper.png", "lr_sensitivity.png",
                     "mnli_enc_vs_dec.png", "learning_curves.png", "sweep_detail.csv", "all_runs.csv"):
            check((out / "report" / name).exists(), f"report file {name}")
        print(checks(df))
        print("\nALL SMOKE TESTS PASSED")
        if keep:
            print(f"results kept in {out}")
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
