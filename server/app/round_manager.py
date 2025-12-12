from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class RoundManager:
	"""
	Manages synchronous FL rounds:
	- Tracks expected updates per round
	- Stores received client updates per round
	- Tracks aggregation status and global models per round
	- Maintains a current_round pointer
	"""

	def __init__(self) -> None:
		self.current_round: int = 0
		self.expected_per_round: Dict[int, int] = {}
		self.received_per_round: Dict[int, List[np.ndarray]] = {}
		self.losses_per_round: Dict[int, List[float]] = {}
		self.aggregated_rounds: Dict[int, bool] = {}
		self.global_models: Dict[int, List] = {}

	def start_next_round(self, expected: int) -> int:
		self.current_round += 1
		round_idx = self.current_round
		self.expected_per_round[round_idx] = expected
		self.received_per_round.setdefault(round_idx, [])
		self.losses_per_round.setdefault(round_idx, [])
		self.aggregated_rounds[round_idx] = False
		return round_idx

	def add_update(self, round_idx: int, weights: np.ndarray, loss: Optional[float] = None) -> Tuple[int, int]:
		if round_idx not in self.received_per_round:
			self.received_per_round[round_idx] = []
		self.received_per_round[round_idx].append(weights)
		if loss is not None:
			self.losses_per_round.setdefault(round_idx, []).append(float(loss))
		received = len(self.received_per_round[round_idx])
		expected = self.expected_per_round.get(round_idx, 0)
		return received, expected

	def get_round_status(self, round_idx: int) -> Dict[str, Any]:
		received = len(self.received_per_round.get(round_idx, []))
		expected = self.expected_per_round.get(round_idx, 0)
		return {
			"round": round_idx,
			"received": received,
			"expected": expected,
			"aggregated": bool(self.aggregated_rounds.get(round_idx, False)),
			"mean_loss": float(np.mean(self.losses_per_round.get(round_idx, []))) if self.losses_per_round.get(round_idx) else None,
		}

	def mark_aggregated(self, round_idx: int, global_weights: List) -> None:
		self.global_models[round_idx] = global_weights
		self.aggregated_rounds[round_idx] = True

	def get_latest_global(self) -> Dict[str, Any]:
		# Return the latest aggregated model if any, else None
		for r in range(self.current_round, -1, -1):
			if r in self.global_models:
				return {"round": r, "global_weights": self.global_models[r]}
		return {"round": self.current_round, "global_weights": None}

	def get_metrics(self) -> List[Dict[str, Any]]:
		metrics: List[Dict[str, Any]] = []
		all_rounds = set(
			list(self.expected_per_round.keys())
			+ list(self.received_per_round.keys())
			+ list(self.aggregated_rounds.keys())
			+ list(self.global_models.keys())
		)
		for r in sorted(all_rounds):
			st = self.get_round_status(r)
			metrics.append(st)
		return metrics


