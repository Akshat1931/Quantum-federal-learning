import os
import time
import pandas as pd
import requests
import streamlit as st

SERVER_URL = os.getenv("SERVER_URL", "http://localhost:8000").rstrip("/")
REFRESH_SEC = int(os.getenv("REFRESH_SEC", "3"))

st.set_page_config(page_title="QFL Dashboard", layout="wide")
st.title("Quantum Federated Learning - Dashboard")
st.caption(f"Server: {SERVER_URL}")

col1, col2, col3 = st.columns(3)

@st.cache_data(ttl=2.0)
def fetch_status():
	try:
		res = requests.get(f"{SERVER_URL}/status", timeout=5)
		res.raise_for_status()
		return res.json()
	except Exception:
		return {}

@st.cache_data(ttl=2.0)
def fetch_metrics():
	try:
		res = requests.get(f"{SERVER_URL}/metrics", timeout=5)
		res.raise_for_status()
		return res.json()
	except Exception:
		return {}

status = fetch_status()
metrics = fetch_metrics()

with col1:
	st.metric("Current Round", status.get("current_round", 0))
with col2:
	st.metric("Connected Clients", status.get("num_connected_clients", 0))
with col3:
	total_pending = sum(status.get("pending_updates", {}).values()) if status.get("pending_updates") else 0
	st.metric("Pending Updates", total_pending)

st.subheader("Rounds")
rounds = metrics.get("rounds", [])
if rounds:
	df = pd.DataFrame(rounds)
	st.dataframe(df.sort_values("round"), use_container_width=True)

	st.subheader("Charts")
	tab1, tab2 = st.tabs(["Updates", "Mean Loss"])
	with tab1:
		dfu = df[["round", "received", "expected"]].set_index("round")
		st.bar_chart(dfu)
	with tab2:
		if "mean_loss" in df.columns:
			st.line_chart(df.set_index("round")[["mean_loss"]])
else:
	st.info("No metrics yet. Start a round and submit updates.")

st.caption("Auto-refreshing every few seconds. Adjust REFRESH_SEC env var as needed.")
time.sleep(REFRESH_SEC)
st.experimental_rerun()


