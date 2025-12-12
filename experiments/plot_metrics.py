import argparse
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import requests


def fetch_metrics(server_url: str) -> Dict[str, Any]:
	resp = requests.get(f"{server_url.rstrip('/')}/metrics", timeout=10)
	resp.raise_for_status()
	return resp.json()


def main():
	parser = argparse.ArgumentParser(description="Plot QFL metrics from server")
	parser.add_argument("--server", type=str, default="http://localhost:8000", help="Server URL")
	args = parser.parse_args()

	data = fetch_metrics(args.server)
	rounds = data.get("rounds", [])
	if not rounds:
		print("No metrics available yet.")
		return

	x = [r["round"] for r in rounds]
	received = [r["received"] for r in rounds]
	expected = [r["expected"] for r in rounds]
	mean_loss = [r.get("mean_loss") if r.get("mean_loss") is not None else float("nan") for r in rounds]

	fig, ax1 = plt.subplots(figsize=(8, 4))
	ax1.set_title("QFL Rounds: Updates and Mean Loss")
	ax1.set_xlabel("Round")
	ax1.set_ylabel("Updates")
	ax1.bar([i - 0.15 for i in x], received, width=0.3, label="received")
	ax1.bar([i + 0.15 for i in x], expected, width=0.3, label="expected")
	ax1.legend(loc="upper left")

	ax2 = ax1.twinx()
	ax2.set_ylabel("Mean Loss")
	ax2.plot(x, mean_loss, color="tab:red", marker="o", label="mean_loss")
	ax2.legend(loc="upper right")

	plt.tight_layout()
	plt.show()


if __name__ == "__main__":
	main()


