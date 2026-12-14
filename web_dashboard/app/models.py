"""Pydantic models for API request/response schemas."""
from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class TaskResult(BaseModel):
    task: str
    paper_score: float
    ours_best_sweep: Optional[float] = None
    ours_seed_mean: Optional[float] = None
    ours_seed_std: Optional[float] = None
    diff: Optional[float] = None


class ModelComparison(BaseModel):
    size: str
    paper_avg: float
    ours_best_sweep_avg: Optional[float] = None
    ours_seed_mean_avg: Optional[float] = None
    tasks: list[TaskResult]


class MNLIEncoderDecoder(BaseModel):
    size: str
    encoder_score: float
    decoder_score: float
    gap_ours: float
    gap_paper: float


class InferenceRequest(BaseModel):
    task: str = Field(..., description="GLUE task name")
    text1: str = Field(..., description="First sentence / premise / question")
    text2: Optional[str] = Field(None, description="Second sentence / hypothesis / sentence2 (for pair tasks)")


class InferenceResponse(BaseModel):
    task: str
    prediction: Any
    confidence: Optional[float] = None
    model_size: str
    model_id: str


class GameRound(BaseModel):
    task: str
    size_a: str
    size_b: str
    score_a: float
    score_b: float
    winner: str


class RunInfo(BaseModel):
    task: str
    size: str
    lr: float
    seed: int
    best_score: float
    best_epoch: int
    train_seconds: float