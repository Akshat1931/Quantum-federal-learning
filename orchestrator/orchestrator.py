import argparse
import time
from typing import Any, Dict

import requests


def start_round(server_url: str, expected: int, timeout: int = 10) -> int:
	resp = requests.post(f"{server_url.rstrip('/')}/start_round", params={"expected": expected}, timeout=timeout)
	resp.raise_for_status()
	return int(resp.json()["round"])


def get_round_status(server_url: str, round_idx: int, timeout: int = 10) -> Dict[str, Any]:
	resp = requests.get(f"{server_url.rstrip('/')}/round_status", params={"round": round_idx}, timeout=timeout)
	resp.raise_for_status()
	return resp.json()


def aggregate(server_url: str, round_idx: int, timeout: int = 30) -> Dict[str, Any]:
	resp = requests.get(f"{server_url.rstrip('/')}/aggregate", params={"round": round_idx}, timeout=timeout)
	resp.raise_for_status()
	return resp.json()


def main():
	parser = argparse.ArgumentParser(description="QFL Orchestrator")
	parser.add_argument("--server", type=str, default="http://localhost:8000", help="Server URL")
	parser.add_argument("--rounds", type=int, default=5, help="Number of rounds")
	parser.add_argument("--expected", type=int, default=2, help="Expected updates per round")
	parser.add_argument("--interval", type=int, default=2, help="Seconds between polls")
	args = parser.parse_args()

	for r in range(1, args.rounds + 1):
		round_idx = start_round(args.server, expected=args.expected)
		print(f"[orchestrator] Started round {round_idx} expecting {args.expected} updates")

		# Wait until expected updates received
		while True:
			status = get_round_status(args.server, round_idx)
			print(f"[orchestrator] Round {round_idx} status: {status['received']}/{status['expected']} aggregated={status['aggregated']}")
			if status["received"] >= status["expected"]:
				break
			time.sleep(args.interval)

		res = aggregate(args.server, round_idx)
		print(f"[orchestrator] Aggregated round {round_idx}: num_updates={res['num_updates']}")


if __name__ == "__main__":
	main()


