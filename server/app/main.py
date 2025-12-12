from typing import Dict, List, Optional, Set, Any

import logging
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .round_manager import RoundManager
from common.fed import fedavg as fedavg_fn

logger = logging.getLogger("aggregator")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="QFL Federated Aggregator", version="0.1.0")

# Allow all origins for local development and demos
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


class SubmitRequest(BaseModel):
	client_id: str = Field(..., description="Client identifier")
	round: int = Field(..., ge=0, description="Training round number")
	weights: List[Any] = Field(
		..., description="Model weights as nested lists (same shape across clients)"
	)
	loss: Optional[float] = Field(default=None, description="Optional client-reported training loss")


class RegisterRequest(BaseModel):
	client_hint: Optional[str] = Field(
		default=None, description="Optional human-readable hint from client"
	)


class RegisterResponse(BaseModel):
	client_id: str


class AggregateResponse(BaseModel):
	round: int
	num_updates: int
	global_weights: List[Any]

class StartRoundResponse(BaseModel):
	round: int
	expected: int

class RoundStatusResponse(BaseModel):
	round: int
	received: int
	expected: int
	aggregated: bool


class GlobalStateResponse(BaseModel):
	round: int
	global_weights: Optional[List[Any]]


class StatusResponse(BaseModel):
	current_round: int
	pending_updates: Dict[int, int]
	num_connected_clients: int


# In-memory state (NOT for production). For demo/local experiments only.
pending_updates: Dict[int, List[np.ndarray]] = {}
connected_clients: Set[str] = set()
global_state: Dict[str, Any] = {
	"round": 0,
	"global_weights": None,  # stored as Python lists for JSON compatibility
}
round_manager = RoundManager()


def _to_array(weights: List[Any]) -> np.ndarray:
	"""
	Convert nested lists to a numpy array.
	Assumes all clients for a given round submit the same shape.
	"""
	return np.asarray(weights, dtype=np.float64)


def _federated_average(arrays: List[np.ndarray]) -> np.ndarray:
	"""
	Element-wise average across clients for FedAvg.
	All arrays must have identical shapes.
	"""
	if not arrays:
		raise ValueError("No arrays provided for averaging.")
	reference_shape = arrays[0].shape
	for a in arrays:
		if a.shape != reference_shape:
			raise ValueError(f"Inconsistent weight shapes: {a.shape} != {reference_shape}")
	# FedAvg: arithmetic mean across the client dimension
	stacked = np.stack(arrays, axis=0)  # shape: (num_clients, ...)
	avg = stacked.mean(axis=0)
	return avg


@app.post("/register", response_model=RegisterResponse)
def register(req: RegisterRequest) -> RegisterResponse:
	"""
	Optional client registration. Assigns or acknowledges a client id.
	For simplicity in this demo, we mint a UUID-like id client_N.
	"""
	client_id = f"client_{len(connected_clients) + 1}"
	connected_clients.add(client_id)
	logger.info("Registered new client_id=%s hint=%s", client_id, req.client_hint)
	return RegisterResponse(client_id=client_id)


@app.post("/submit")
def submit_update(req: SubmitRequest) -> Dict[str, Any]:
	"""
	Receive a client's local model update for a given round.
	Stores the numpy array in an in-memory queue keyed by round.
	"""
	if not req.client_id:
		raise HTTPException(status_code=400, detail="client_id is required")
	try:
		arr = _to_array(req.weights)
	except Exception as e:
		logger.exception("Failed to parse weights: %s", e)
		raise HTTPException(status_code=400, detail=f"Invalid weights: {e}")
	connected_clients.add(req.client_id)
	pending_updates.setdefault(req.round, []).append(arr)
	received, expected = round_manager.add_update(req.round, arr, loss=req.loss)
	logger.info(
		"Received update: client_id=%s round=%d shape=%s loss=%s",
		req.client_id,
		req.round,
		arr.shape,
		req.loss,
	)
	return {"status": "ok", "round": req.round, "queued": len(pending_updates[req.round]), "received": received, "expected": expected}


@app.get("/aggregate", response_model=AggregateResponse)
def aggregate(round: int = Query(..., ge=0, description="Round to aggregate")) -> AggregateResponse:
	"""
	Run FedAvg for all updates queued for the given round.
	- Validates that there is at least one update
	- Computes element-wise mean (FedAvg)
	- Updates global_state and advances current round pointer
	- Empties the queue for that round
	"""
	updates = pending_updates.get(round, [])
	if not updates:
		raise HTTPException(status_code=400, detail=f"No pending updates for round {round}")
	try:
		# Use shared fedavg implementation for robustness
		global_avg = np.asarray(fedavg_fn([u for u in updates]), dtype=np.float64)
	except ValueError as e:
		logger.exception("Aggregation error: %s", e)
		raise HTTPException(status_code=400, detail=str(e))
	global_state["round"] = round
	global_state["global_weights"] = global_avg.tolist()
	round_manager.mark_aggregated(round, global_state["global_weights"])
	# Clear processed updates for the round
	num = len(updates)
	pending_updates.pop(round, None)
	logger.info("Aggregated round=%d from %d updates", round, num)
	return AggregateResponse(round=round, num_updates=num, global_weights=global_state["global_weights"])


@app.get("/get_global", response_model=GlobalStateResponse)
def get_global() -> GlobalStateResponse:
	"""
	Return the latest global weights and current round.
	"""
	latest = round_manager.get_latest_global()
	return GlobalStateResponse(round=int(latest["round"]), global_weights=latest["global_weights"])


@app.get("/status", response_model=StatusResponse)
def status() -> StatusResponse:
	"""
	Quick status endpoint for monitoring.
	"""
	pending_counts: Dict[int, int] = {r: len(updates) for r, updates in pending_updates.items()}
	return StatusResponse(
		current_round=max(global_state["round"], round_manager.current_round),
		pending_updates=pending_counts,
		num_connected_clients=len(connected_clients),
	)


@app.post("/start_round", response_model=StartRoundResponse)
def start_round(expected: int = Query(..., ge=1, description="Expected number of client updates")) -> StartRoundResponse:
	"""
	Start the next round and record expected update count.
	"""
	round_idx = round_manager.start_next_round(expected=expected)
	logger.info("Started round=%d expected=%d", round_idx, expected)
	return StartRoundResponse(round=round_idx, expected=expected)


@app.get("/round_status", response_model=RoundStatusResponse)
def round_status(round: int = Query(..., ge=0, description="Round to query")) -> RoundStatusResponse:
	"""
	Return how many updates have been received and whether the round has been aggregated.
	"""
	st = round_manager.get_round_status(round)
	return RoundStatusResponse(**st)


@app.get("/current_round")
def current_round() -> Dict[str, int]:
	return {"round": round_manager.current_round}


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
	"""
	Return per-round metrics including received/expected counts, aggregation status, and mean client loss if reported.
	"""
	return {"current_round": round_manager.current_round, "rounds": round_manager.get_metrics()}


