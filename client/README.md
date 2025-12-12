# QFL Quantum Client

PennyLane-based quantum client that trains a small VQC locally and participates in federated rounds with the aggregator.

## Environment

- `SERVER_URL` — aggregator base URL (default `http://localhost:8000`)
- `CLIENT_ID` — unique client id (e.g., `client_1`, `client_2`)

## Run locally

From repository root, with your Python venv active:

```bash
cd client
pip install -e .
SERVER_URL=http://localhost:8000 CLIENT_ID=client_1 python client.py --rounds 5 --sleep 3
```

Run a second client in another terminal:

```bash
cd client
SERVER_URL=http://localhost:8000 CLIENT_ID=client_2 python client.py --rounds 5 --sleep 3
```

Options:

- `--rounds` number of federated rounds (default 5)
- `--sleep` seconds to wait between submit and polling (default 3)
- `--layers` VQC layers (default 2)
- `--qubits` number of qubits (default 4)
- `--seed` random seed (optional)

## Docker

Build and run:

```bash
cd client
docker build -t qfl-client:latest .
docker run --rm -e SERVER_URL=http://host.docker.internal:8000 -e CLIENT_ID=client_1 qfl-client:latest
```

Run a second container with a different `CLIENT_ID`:

```bash
docker run --rm -e SERVER_URL=http://host.docker.internal:8000 -e CLIENT_ID=client_2 qfl-client:latest
```

Notes:

- The client sends round in both the request body and as a query parameter for compatibility with the aggregator.
- The client polls `/get_global` and, when a newer global model is available for its current round, uses it to initialize the next round.

## Tests

From the project root:

```bash
pytest -q
```

## Metrics
- Clients now submit their last training loss with updates.
- View server metrics at `/metrics`, plot with `python experiments/plot_metrics.py`, or run the Streamlit dashboard.



