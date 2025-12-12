# Quantum Federated Learning (QFL)

Quantum Federated Learning with PennyLane (quantum clients) and FastAPI (federated aggregator). Multiple simulated clients train small VQCs on local shards, send parameter updates to the aggregator, which performs FedAvg and returns a new global model per round. Includes basic orchestration, Docker setup, and tests.

## Repository layout

- `server/` — FastAPI aggregator (FedAvg, round manager)
- `client/` — PennyLane VQC client and CLI
- `common/` — shared utilities (fedavg, serialization, config)
- `orchestrator/` — optional script to drive synchronous rounds
- `docker-compose.yml` — compose file to run server + multiple clients
- `tests/` — unit tests and small dataset generation
- `data/` — toy dataset (auto-created by tests)

## Quickstart (local Python)

1) Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\activate
```

2) Install server and client

```bash
cd server && pip install -e . && cd ..
cd client && pip install -e . && cd ..
```

3) Start the server

```bash
cd server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open API docs: `http://localhost:8000/docs`.

4) Start a client (in a separate terminal)

The client reads `SERVER_URL` and `CLIENT_ID` from environment variables:

```bash
cd client
SERVER_URL=http://localhost:8000 CLIENT_ID=client_1 python client.py --rounds 3
```

Start a second client similarly with `CLIENT_ID=client_2`.

Optional: start the orchestrator to drive synchronous rounds

```bash
python orchestrator/orchestrator.py --server http://localhost:8000 --rounds 3 --expected 2
```

## Quickstart (Docker)

```bash
docker compose up --build
```

This starts:
- `server` at `http://localhost:8000` (docs at `/docs`)
- `client1` and `client2`, each submitting local updates

Stop all services:

```bash
docker compose down
```

You can also use the provided `Makefile`:

```bash
make up
make down
```

## Running tests

From the project root:

```bash
pytest -q
```

This will also create a tiny dataset in `data/` if missing.

## Troubleshooting

- CORS: The server enables permissive CORS for local use. If calling from a browser fails, verify the origin and check `server/app/main.py` CORS settings.
- Port conflicts: Ensure port `8000` is free, or change `--port` when starting Uvicorn and update `SERVER_URL` for clients.
- PennyLane backend: The client uses `default.qubit` by default. You can switch devices (e.g., `lightning.qubit`) by editing `client/client.py` `build_circuit`. Some backends require extra packages.
- Sync rounds: When using the orchestrator, clients wait for `/current_round` before training, and polls `/round_status` until aggregated. If progress stalls, verify the orchestrator is running and `expected` matches the number of active clients.


