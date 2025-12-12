"""
Shared configuration constants for QFL server and clients.
Keep this lightweight and import-safe in all environments.
"""

# Network / server
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000

# Federated defaults
DEFAULT_ROUNDS = 5
TRAIN_EPOCHS_DEFAULT = 3

# Client networking timeouts (seconds)
SUBMIT_TIMEOUT_S = 10
CLIENT_POLL_INTERVAL_S = 2
CLIENT_POLL_TIMEOUT_S = 120

# Misc
DEFAULT_NUM_LAYERS = 2
DEFAULT_NUM_QUBITS = 4


