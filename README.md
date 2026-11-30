# Neural Lab

An open, hands-on neural network laboratory. Learn how neural networks work by building, training, and inspecting them — starting with a NumPy implementation written from scratch.

## What is included

- **Interactive web workspace** built with React + Vite.
- **From-scratch neural network engine** in Python/NumPy: dense layers, tanh hidden activation, sigmoid output, softmax utility, cross-entropy, backpropagation, mini-batches, and SGD.
- **Live XOR experiment** in the browser so the core experience works immediately without a backend.
- **FastAPI service** for running training jobs through the Python engine.
- **Network inspector** showing layers, parameters, and training metrics.
- **Experiment controls** for epochs, learning rate, hidden units, and batch size.

> This is an educational research project, not a general-purpose AI model. Image, handwriting, and text recognition are planned extensions; they are not represented as completed features.

## Project structure

```
frontend/       React web application
backend/        FastAPI + NumPy neural engine
```

## Run the web app

Requirements: Node.js 18+

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (usually http://localhost:5173).

The browser playground includes a self-contained XOR trainer, so you can explore training without setting up Python.

## Run the Python engine

Requirements: Python 3.10+

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API documentation: http://127.0.0.1:8000/docs

Set `VITE_API_URL=http://127.0.0.1:8000` in `frontend/.env` to connect the web app to the Python API.

## API

- `GET /health` — service status
- `GET /api/info` — engine capabilities
- `POST /api/train` — train a dense network on a supported toy dataset
- `POST /api/predict` — run inference with a supplied trained model payload

## Deployment

- Deploy `frontend` as a Vercel project with **Root Directory** set to `frontend`.
- Deploy `backend` to a Python ASGI host that supports FastAPI. Set `CORS_ORIGINS` to your frontend origin and configure `VITE_API_URL` in Vercel.

## Roadmap

1. [x] Dense neural network from scratch (NumPy)
2. [x] XOR learning experiment
3. [x] Interactive training dashboard and metrics
4. [ ] Dataset upload and preprocessing
5. [ ] MNIST handwriting recognition
6. [ ] Convolutional neural networks
7. [ ] Text classification and sequence models
8. [ ] Experiment persistence and model export

## Principles

- Explain the mechanics; don't hide them behind a black box.
- Start small, validate the mathematics, then scale up.
- Never label simulated or planned capabilities as completed.
