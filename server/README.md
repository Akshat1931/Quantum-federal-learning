# QFL Federated Aggregator (FastAPI)

Minimal FastAPI service implementing a Federated Averaging (FedAvg) aggregator for local experiments. Clients submit nested-list model weights per round; the server averages updates and exposes the latest global model.

## Endpoints

- `POST /register` — optional registration, returns assigned `client_id`
- `POST /submit` — submit update for a round
  - Body: `{"client_id": str, "round": int, "weights": nested-list}`
- `GET /aggregate?round={int}` — run FedAvg for that round
- `GET /get_global` — get latest global weights and current round
- `GET /status` — quick server status

## Run locally (no Docker)

From the repository root (ensure your virtual environment is active):

```bash
cd server
pip install -e .
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open docs at `http://localhost:8000/docs`.

## Build and run with Docker

```bash
cd server
docker build -t qfl-aggregator:latest .
docker run --rm -p 8000:8000 qfl-aggregator:latest
```

Open docs at `http://localhost:8000/docs`.

## Notes

- This service stores state in-memory; it is not persistent and not suited for production.
- FedAvg assumes all clients submit identical weight shapes for a given round.
- CORS is set to allow all origins for local testing. Adjust for production.

## Tests

From the project root:

```bash
pytest -q
```

## Metrics and Dashboard

- The server exposes `/metrics` with per-round `received`, `expected`, `aggregated`, and `mean_loss` (if clients report loss).
- Quick plot: `python experiments/plot_metrics.py --server http://localhost:8000`
- Dashboard (optional):
  - `cd dashboard && pip install -e .`
  - `SERVER_URL=http://localhost:8000 streamlit run streamlit_app.py`



