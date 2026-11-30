from __future__ import annotations

import os
from typing import Any
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .engine import DenseNetwork, train_experiment

origins = os.getenv("CORS_ORIGINS", "*").split(",")
app = FastAPI(title="Neural Lab API", version="0.1.0",
              description="An educational neural network engine built with NumPy.")
app.add_middleware(
    CORSMiddleware, allow_origins=[o.strip() for o in origins],
    allow_credentials=False, allow_methods=["*"], allow_headers=["*"],
)


class TrainRequest(BaseModel):
    dataset: str = "xor"
    epochs: int = Field(default=1200, ge=1, le=10000)
    learning_rate: float = Field(default=0.8, gt=0, le=5)
    hidden_size: int = Field(default=8, ge=2, le=64)
    batch_size: int = Field(default=4, ge=1, le=4)
    seed: int = 42


class PredictRequest(BaseModel):
    model: dict[str, Any]
    inputs: list[list[float]]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "neural-lab-api"}


@app.get("/api/info")
def info() -> dict[str, Any]:
    return {
        "name": "Neural Lab Engine",
        "implementation": "NumPy from scratch",
        "features": ["dense layers", "tanh hidden activation", "sigmoid output",
                     "backpropagation", "mini-batch SGD", "XOR / AND / OR datasets"],
    }


@app.post("/api/train")
def train(request: TrainRequest) -> dict[str, Any]:
    try:
        return train_experiment(request.dataset, request.epochs,
                                request.learning_rate, request.hidden_size,
                                request.batch_size, request.seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    try:
        model = DenseNetwork.from_export(request.model)
        values = np.asarray(request.inputs, dtype=float)
        if values.ndim != 2 or values.shape[1] != model.input_size:
            raise ValueError(f"Each input must contain {model.input_size} values.")
        output = model.predict(values)
        return {"predictions": output.tolist()}
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
