# Neural Lab API

A small FastAPI service wrapping the educational NumPy neural network engine.

## Local development

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

## Tests

From this directory:

```bash
python -m unittest discover -s tests -v
```

## Hosting

Deploy this folder to a Python ASGI host. Start command:

```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

Set `CORS_ORIGINS` to the deployed frontend origin. The frontend uses `VITE_API_URL` to reach this service.
