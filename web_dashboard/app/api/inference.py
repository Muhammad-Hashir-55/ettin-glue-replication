"""Feature 2: Interactive 'Try the Model' API."""
from __future__ import annotations

import torch
from pathlib import Path
from fastapi import APIRouter, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification, AutoModel

from ..utils import (
    get_task_data_for_inference,
    TASK_LABELS,
    PAIR_TASKS,
    SINGLE_TASKS,
    MODEL_SIZES,
    GLUE_TASKS,
)
from ..config import templates, RESULTS_DIR
from ..models import InferenceRequest, InferenceResponse

router = APIRouter()

# Model cache: (arch, size, task) -> (model, tokenizer, config_info)
_model_cache: dict[tuple[str, str, str], dict] = {}


def _get_best_run_for_task(task: str, size: str, arch: str = "encoder") -> dict | None:
    """Find the best sweep run for a task/size/arch and return its info."""
    import json
    from pathlib import Path

    base = RESULTS_DIR / f"{arch}-{size}" / task / "sweep"
    if not base.exists():
        return None

    best = None
    best_score = -float("inf")
    for run_dir in base.iterdir():
        result_file = run_dir / "result.json"
        if not result_file.exists():
            continue
        try:
            r = json.loads(result_file.read_text())
        except Exception:
            continue
        score = r.get("best_score")
        if score is not None and score > best_score:
            best_score = score
            best = {
                "lr": r["spec"]["lr"],
                "seed": r["spec"]["seed"],
                "best_score": score,
                "best_epoch": r.get("best_epoch"),
                "model_id": r.get("model_id", ""),
                "ckpt": r.get("ckpt"),
                "best_metrics": r.get("best_metrics", {}),
                "result_dir": str(run_dir),
            }
    return best


def _load_model(arch: str, size: str, task: str):
    """Load model and tokenizer for inference, with caching."""
    key = (arch, size, task)
    if key in _model_cache:
        return _model_cache[key]

    best = _get_best_run_for_task(task, size, arch)
    if best is None:
        return None

    model_id = best["model_id"]
    try:
        checkpoint = best.get("ckpt")
        if checkpoint and not Path(checkpoint).is_file() and task == "mnli":
            selected_checkpoint = Path(checkpoint).parent / "mnli_best.pt"
            if selected_checkpoint.is_file():
                checkpoint = str(selected_checkpoint)
        if not checkpoint or not Path(checkpoint).is_file():
            return {
                "error": (
                    "The fine-tuned task weights were not saved for this run. "
                    "The results folder contains metrics only, so this run cannot be used for inference."
                )
            }
        if arch == "encoder":
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            config = AutoConfig.from_pretrained(model_id)
            classifier_weight = state.get("classifier.weight")
            if classifier_weight is not None:
                config.num_labels = classifier_weight.shape[0]
            model = AutoModelForSequenceClassification.from_pretrained(model_id, config=config)
            model.load_state_dict(state)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModel.from_pretrained(model_id)

        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()

        info = {
            "model": model,
            "tokenizer": tokenizer,
            "best": best,
        }
        _model_cache[key] = info
        return info
    except Exception as e:
        return {"error": str(e)}


@router.get("", response_class=HTMLResponse)
async def inference_page(request: Request):
    return templates.TemplateResponse(
        request,
        "inference.html",
        {
            "model_sizes": MODEL_SIZES,
            "glue_tasks": GLUE_TASKS,
            "task_labels": TASK_LABELS,
            "pair_tasks": sorted(PAIR_TASKS),
            "single_tasks": sorted(SINGLE_TASKS),
        },
    )


@router.post("/predict")
async def predict(
    task: str = Form(...),
    size: str = Form("68m"),
    text1: str = Form(...),
    text2: str = Form(""),
):
    """Run inference on the given text using the best model for the task."""
    if size not in MODEL_SIZES or task not in GLUE_TASKS:
        return JSONResponse({"error": "Choose a supported GLUE task and model size."}, status_code=422)
    info = _load_model("encoder", size, task)
    if info is None:
        return JSONResponse({"error": f"No model found for task={task}, size={size}"}, status_code=404)
    if "error" in info:
        return JSONResponse({"error": info["error"]}, status_code=503)

    model = info["model"]
    tokenizer = info["tokenizer"]
    best = info["best"]

    try:
        is_pair = task in PAIR_TASKS
        is_regression = task == "stsb"

        if is_pair and text2.strip():
            inputs = tokenizer(text1, text2, truncation=True, max_length=256, return_tensors="pt")
        else:
            inputs = tokenizer(text1, truncation=True, max_length=256, return_tensors="pt")

        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits

        if is_regression:
            # STS-B: single value 0-5
            prediction = float(logits.squeeze().cpu().item())
            # Scale to 0-5 if needed (logits are raw)
            confidence = None
        else:
            probs = torch.softmax(logits, dim=-1)
            pred_id = int(probs.argmax(dim=-1).cpu().item())
            confidence = float(probs[0, pred_id].cpu().item())

            if task == "cola":
                labels = ["unacceptable", "acceptable"]
            elif task == "mnli":
                labels = ["entailment", "neutral", "contradiction"]
            else:
                labels = ["negative", "positive"]

            prediction = labels[pred_id] if pred_id < len(labels) else str(pred_id)

        return JSONResponse({
            "task": task,
            "size": size,
            "prediction": prediction,
            "confidence": confidence,
            "model_id": best["model_id"],
            "best_score": best["best_score"],
            "best_lr": best["lr"],
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
