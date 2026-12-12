"""Model construction.

Encoder  : Hugging Face `ModernBertForSequenceClassification` on top of the Ettin encoder checkpoint.
           Mean pooling (the setting used in the ModernBERT / Ettin training code), then the usual
           dense + GELU + norm head and a linear classifier.  The checkpoint was trained as a masked LM,
           so the dense+norm head is loaded from it and only the final linear layer is new.
Decoder  : the Ettin decoder backbone (`AutoModel`) with last-token pooling and ONE linear layer.
           This is exactly the choice written in the project proposal.

For RTE, MRPC and STS-B the encoder starts from the best MNLI checkpoint.  All weights are copied
except the final linear classifier (3 outputs for MNLI, 2 or 1 for these tasks), which is re-initialised.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import model_id


class DecoderLastTokenClassifier(nn.Module):
    """Decoder backbone + linear head on the hidden state of the last real (non-pad) token."""

    def __init__(self, backbone: nn.Module, hidden_size: int, num_labels: int, dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # index of the last token with attention_mask == 1 (works for left and right padding)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        last = (attention_mask.to(positions.dtype) * positions).argmax(dim=1)
        pooled = hidden[torch.arange(input_ids.shape[0], device=input_ids.device), last]
        return self.classifier(self.drop(pooled))


def logits_of(output) -> torch.Tensor:
    return output.logits if hasattr(output, "logits") else output


def build_model(arch: str, size: str, num_labels: int, init_ckpt: str | None = None,
                pooling: str = "mean", attn_implementation: str | None = None, log=print):
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification

    name = model_id(arch, size)
    kwargs = {}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    if arch == "encoder":
        cfg = AutoConfig.from_pretrained(name)
        cfg.num_labels = num_labels
        cfg.classifier_pooling = pooling
        # Some transformers versions compile parts of ModernBERT with torch.compile.  With dynamic padding the
        # batch shape changes all the time, which causes recompiles and slow starts.  Turn it off.
        cfg.reference_compile = False
        model = AutoModelForSequenceClassification.from_pretrained(name, config=cfg, **kwargs)
        if init_ckpt:
            load_mnli_weights(model, init_ckpt, log=log)
        return model

    if arch == "decoder":
        if init_ckpt:
            raise ValueError("MNLI initialisation is only used for encoders.")
        backbone = AutoModel.from_pretrained(name, **kwargs)
        return DecoderLastTokenClassifier(backbone, backbone.config.hidden_size, num_labels)

    raise ValueError(f"unknown arch {arch}")


def load_mnli_weights(model: nn.Module, ckpt_path: str, log=print) -> None:
    """Copy every weight of an MNLI-fine-tuned checkpoint except the final linear classifier."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith("classifier.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"MNLI checkpoint does not fit the model. missing={bad_missing[:5]} unexpected={unexpected[:5]}")
    log(f"initialised from MNLI checkpoint {ckpt_path} (classifier re-initialised)")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
