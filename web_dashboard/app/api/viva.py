"""Viva support pages backed by the retained MNLI checkpoints and preprocessing code."""
from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any

import torch
from fastapi import APIRouter, Form
from fastapi.responses import JSONResponse
from transformers import AutoTokenizer

from ..config import MODEL_SIZES
from .inference import _get_best_run_for_task, _load_model

router = APIRouter()
_tokenizers: dict[str, Any] = {}
_tokenizer_lock = Lock()
_analysis_cache: dict[str, dict] = {}
_analysis_lock = Lock()
_MNLI_LABELS = ("entailment", "neutral", "contradiction")
_MAX_LENGTH = 256


def _tokenizer_for(size: str):
    best = _get_best_run_for_task("mnli", size)
    if best is None:
        raise ValueError(f"No MNLI run metadata is available for the {size.upper()} encoder.")
    model_id = best["model_id"]
    with _tokenizer_lock:
        if model_id not in _tokenizers:
            _tokenizers[model_id] = AutoTokenizer.from_pretrained(model_id)
    return _tokenizers[model_id], best


@router.post("/preprocess")
def preprocessing_preview(
    size: str = Form("68m"),
    premise: str = Form(...),
    hypothesis: str = Form(...),
):
    """Show the actual ModernBERT tokenizer output used for an MNLI text pair."""
    if size not in MODEL_SIZES:
        return JSONResponse({"error": "Choose one of the available encoder sizes."}, status_code=422)
    if not premise.strip() or not hypothesis.strip():
        return JSONResponse({"error": "Enter both a premise and a hypothesis."}, status_code=422)
    try:
        tokenizer, best = _tokenizer_for(size)
        full = tokenizer(premise, hypothesis, truncation=False, add_special_tokens=True)
        encoded = tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=_MAX_LENGTH,
            return_attention_mask=True,
            add_special_tokens=True,
        )
        ids = encoded["input_ids"]
        tokens = tokenizer.convert_ids_to_tokens(ids)
        special_ids = set(tokenizer.all_special_ids)
        return {
            "model_id": best["model_id"],
            "max_length": _MAX_LENGTH,
            "original_length": len(full["input_ids"]),
            "was_truncated": len(full["input_ids"]) > _MAX_LENGTH,
            "input_shape": [1, len(ids)],
            "token_count": len(ids),
            "special_token_count": sum(token_id in special_ids for token_id in ids),
            "tokens": [
                {"position": i, "token": token, "id": token_id,
                 "attention": encoded["attention_mask"][i], "special": token_id in special_ids}
                for i, (token, token_id) in enumerate(zip(tokens, ids))
            ],
            "pipeline": [
                "Raw premise and hypothesis",
                "Ettin encoder tokenizer with pair special tokens",
                f"Truncation at { _MAX_LENGTH } tokens",
                "input_ids and attention_mask (training batches are dynamically padded later)",
            ],
        }
    except Exception as exc:
        return JSONResponse({"error": f"Could not load the Ettin tokenizer: {exc}"}, status_code=503)


@router.post("/errors")
def mnli_error_analysis(size: str = Form("68m")):
    """Evaluate the retained checkpoint on MNLI validation_matched and return real errors."""
    if size not in MODEL_SIZES:
        return JSONResponse({"error": "Choose one of the available encoder sizes."}, status_code=422)
    with _analysis_lock:
        if size in _analysis_cache:
            return _analysis_cache[size]
        try:
            from datasets import load_dataset

            info = _load_model("encoder", size, "mnli")
            if info is None:
                return JSONResponse({"error": f"No MNLI results are available for {size.upper()}"}, status_code=404)
            if "error" in info:
                return JSONResponse({"error": info["error"]}, status_code=503)

            dataset = load_dataset("nyu-mll/glue", "mnli", split="validation_matched")
            model = info["model"]
            tokenizer = info["tokenizer"]
            device = next(model.parameters()).device
            total = len(dataset)
            correct = 0
            confusion = [[0 for _ in _MNLI_LABELS] for _ in _MNLI_LABELS]
            mistakes: list[dict] = []
            batch_size = 32

            model.eval()
            with torch.inference_mode():
                for start in range(0, total, batch_size):
                    batch = dataset[start : start + batch_size]
                    encoded = tokenizer(
                        batch["premise"], batch["hypothesis"],
                        truncation=True, max_length=_MAX_LENGTH,
                        padding=True, return_tensors="pt",
                    )
                    encoded = {key: value.to(device) for key, value in encoded.items()}
                    logits = model(**encoded).logits
                    probabilities = torch.softmax(logits, dim=-1).cpu()
                    predictions = probabilities.argmax(dim=-1).tolist()
                    golds = batch["label"]
                    for offset, (gold, predicted) in enumerate(zip(golds, predictions)):
                        gold = int(gold)
                        confusion[gold][predicted] += 1
                        correct += int(gold == predicted)
                        if gold != predicted:
                            probs = probabilities[offset].tolist()
                            row = start + offset
                            example = {
                                "row": batch.get("idx", list(range(start, start + len(golds))))[offset],
                                "gold": _MNLI_LABELS[gold],
                                "predicted": _MNLI_LABELS[predicted],
                                "confidence": round(float(probs[predicted]), 4),
                                "premise": batch["premise"][offset],
                                "hypothesis": batch["hypothesis"][offset],
                                "label_probabilities": {
                                    label: round(float(probs[i]), 4)
                                    for i, label in enumerate(_MNLI_LABELS)
                                },
                            }
                            mistakes.append(example)

            mistakes.sort(key=lambda item: item["confidence"], reverse=True)
            best = info["best"]
            response = {
                "task": "MNLI",
                "split": "validation_matched",
                "size": size,
                "model_id": best["model_id"],
                "best_learning_rate": best["lr"],
                "checkpoint_file": Path(best["ckpt"]).name if best.get("ckpt") else None,
                "recorded_matched_accuracy": best.get("best_metrics", {}).get("acc_m"),
                "correct": correct,
                "total": total,
                "accuracy": round(correct / total * 100, 3) if total else None,
                "error_count": total - correct,
                "confusion": confusion,
                "labels": list(_MNLI_LABELS),
                "examples": mistakes[:20],
                "examples_returned": min(20, len(mistakes)),
                "examples_sorted_by": "model confidence in its incorrect prediction, descending",
                "note": "This is a fresh evaluation on the official matched validation split, not saved per-example predictions. The test split is not used.",
            }
            _analysis_cache[size] = response
            return response
        except Exception as exc:
            return JSONResponse(
                {"error": f"Error analysis could not run: {exc}. It needs the `datasets` package and access to the GLUE validation data."},
                status_code=503,
            )
