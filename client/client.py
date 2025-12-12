import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is on sys.path so imports like `common.*` work when running as a script
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
	sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pennylane as qml
import requests
from common.config import CLIENT_POLL_INTERVAL_S, CLIENT_POLL_TIMEOUT_S, TRAIN_EPOCHS_DEFAULT


def build_circuit(n_qubits: int, n_layers: int, seed: Optional[int] = None):
	"""
	Build a small VQC: AngleEmbedding + StronglyEntanglingLayers.
	Returns (device, circuit_qnode, init_weights).
	"""
	if seed is not None:
		np.random.seed(seed)
	dev = qml.device("default.qubit", wires=n_qubits)

	@qml.qnode(dev)
	def circuit(features: np.ndarray, weights: np.ndarray) -> float:
		qml.AngleEmbedding(features, wires=range(n_qubits))
		qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
		return qml.expval(qml.PauliZ(0))


	init_weights = 0.01 * np.random.randn(n_layers, n_qubits, 3).astype(np.float64)
	return dev, circuit, init_weights


def loss(circuit, x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
	"""
	Simple MSE loss between circuit expectation and target in {-1, 1}.
	"""
	preds = [circuit(xi, weights) for xi in x]
	preds = np.array(preds, dtype=np.float64)
	return np.mean((preds - y) ** 2)


def local_train(
	n_epochs: int = 3,
	n_layers: int = 2,
	n_qubits: int = 4,
	seed: Optional[int] = None,
	init_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
	"""
	Generate a tiny synthetic dataset and train with GradientDescentOptimizer.
	Returns (trained_weights, info).
	"""
	dev, circuit, w0 = build_circuit(n_qubits=n_qubits, n_layers=n_layers, seed=seed)
	if init_weights is not None:
		w = np.array(init_weights, dtype=np.float64)
	else:
		w = w0

	# Synthetic dataset: X ~ N(0,1), y in {-1,1}
	n_samples = 32
	x = np.random.randn(n_samples, n_qubits).astype(np.float64)
	y_bin = (np.random.rand(n_samples) > 0.5).astype(np.float64)
	y = 2.0 * y_bin - 1.0

	opt = qml.GradientDescentOptimizer(stepsize=0.1)

	def objective(weights: np.ndarray) -> float:
		return loss(circuit, x, y, weights)

	history = []
	for epoch in range(n_epochs):
		w, current_loss = opt.step_and_cost(objective, w)
		history.append(float(current_loss))
	return w, {"loss_history": history}


def send_update(server_url: str, client_id: str, round_idx: int, weights: np.ndarray, timeout: int = 10) -> Dict[str, Any]:
	"""
	Send local update to aggregator. Sends round both in query and body for compatibility.
	"""
	payload = {
		"client_id": client_id,
		"round": round_idx,
		"weights": weights.tolist(),
	}
	# Include last loss if available in context (set by caller)
	url = f"{server_url.rstrip('/')}/submit"
	params = {"round": round_idx}
	resp = requests.post(url, params=params, json=payload, timeout=timeout)
	resp.raise_for_status()
	return resp.json()


def poll_global(server_url: str, min_round: int, timeout_s: int = 60, interval_s: int = 2) -> Optional[Dict[str, Any]]:
	"""
	Poll the aggregator for the latest global model until at least min_round is available or timeout.
	"""
	deadline = time.time() + timeout_s
	url = f"{server_url.rstrip('/')}/get_global"
	while time.time() < deadline:
		try:
			resp = requests.get(url, timeout=10)
			resp.raise_for_status()
			data = resp.json()
			if data.get("global_weights") is not None and int(data.get("round", -1)) >= min_round:
				return data
		except requests.RequestException:
			pass
		time.sleep(interval_s)
	return None


def get_current_round(server_url: str, timeout: int = 10) -> int:
	resp = requests.get(f"{server_url.rstrip('/')}/current_round", timeout=timeout)
	resp.raise_for_status()
	return int(resp.json().get("round", 0))


def get_round_status(server_url: str, round_idx: int, timeout: int = 10) -> Dict[str, Any]:
	resp = requests.get(f"{server_url.rstrip('/')}/round_status", params={"round": round_idx}, timeout=timeout)
	resp.raise_for_status()
	return resp.json()


def run_federated_rounds(
	server_url: str,
	client_id: str,
	rounds: int,
	sleep_between_s: int,
	n_layers: int,
	n_qubits: int,
	seed: Optional[int],
):
	"""
	Main loop: for each round, locally train, send update, then poll for global model to update weights.
	"""
	global_weights: Optional[np.ndarray] = None
	for r in range(1, rounds + 1):
		# Wait until orchestrator/server starts the round
		while True:
			try:
				cur = get_current_round(server_url, timeout=10)
				if cur >= r:
					break
			except requests.RequestException:
				pass
			time.sleep(CLIENT_POLL_INTERVAL_S)

		# Fetch latest global for initialization if available
		try:
			gs = poll_global(server_url, min_round=r - 1 if r > 1 else 0, timeout_s=CLIENT_POLL_TIMEOUT_S, interval_s=CLIENT_POLL_INTERVAL_S)
			if gs and gs.get("global_weights") is not None:
				global_weights = np.asarray(gs["global_weights"], dtype=np.float64)
		except requests.RequestException:
			pass

		w_trained, info = local_train(
			n_epochs=TRAIN_EPOCHS_DEFAULT, n_layers=n_layers, n_qubits=n_qubits, seed=seed, init_weights=global_weights
		)
		print(f"[{client_id}] Round {r} local training done. Last loss={info['loss_history'][-1]:.4f}")

		try:
			# Attach last loss to payload
			last_loss = float(info["loss_history"][-1]) if info.get("loss_history") else None
			payload_loss = last_loss if last_loss is not None else None
			# Manually attach to payload by inlining here to avoid changing send_update signature
			url = f"{server_url.rstrip('/')}/submit"
			params = {"round": r}
			payload = {"client_id": client_id, "round": r, "weights": w_trained.tolist(), "loss": payload_loss}
			res = requests.post(url, params=params, json=payload, timeout=10)
			res.raise_for_status()
			res = res.json()
			print(f"[{client_id}] Submitted update for round {r}: {json.dumps(res)}")
		except requests.RequestException as e:
			print(f"[{client_id}] Failed to submit update: {e}")
			time.sleep(sleep_between_s)
			continue

		# Wait until server aggregates this round
		t_deadline = time.time() + CLIENT_POLL_TIMEOUT_S
		aggregated = False
		while time.time() < t_deadline and not aggregated:
			try:
				st = get_round_status(server_url, r, timeout=10)
				aggregated = bool(st.get("aggregated", False))
				if aggregated:
					break
			except requests.RequestException:
				pass
			time.sleep(CLIENT_POLL_INTERVAL_S)

		global_state = poll_global(server_url, min_round=r, timeout_s=CLIENT_POLL_TIMEOUT_S, interval_s=CLIENT_POLL_INTERVAL_S)
		if global_state and global_state.get("global_weights") is not None:
			global_weights = np.asarray(global_state["global_weights"], dtype=np.float64)
			print(f"[{client_id}] Fetched global for round {global_state['round']}.")
		else:
			print(f"[{client_id}] No global model available for round {r} within timeout.")


def main():
	parser = argparse.ArgumentParser(description="QFL Quantum Client")
	parser.add_argument("--rounds", type=int, default=5, help="Number of federated rounds")
	parser.add_argument("--sleep", type=int, default=3, help="Seconds to sleep between submit and poll")
	parser.add_argument("--layers", type=int, default=2, help="Number of StronglyEntanglingLayers layers")
	parser.add_argument("--qubits", type=int, default=4, help="Number of qubits (wires)")
	parser.add_argument("--seed", type=int, default=None, help="Random seed")
	args = parser.parse_args()

	server_url = os.getenv("SERVER_URL", "http://localhost:8000")
	client_id = os.getenv("CLIENT_ID", "client_local")

	print(f"Server: {server_url} | Client: {client_id}")
	run_federated_rounds(
		server_url=server_url,
		client_id=client_id,
		rounds=args.rounds,
		sleep_between_s=args.sleep,
		n_layers=args.layers,
		n_qubits=args.qubits,
		seed=args.seed,
	)


if __name__ == "__main__":
	main()


