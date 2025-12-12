import os
from pathlib import Path

import numpy as np

from common.serial import to_json_compatible, from_json_compatible


def test_to_json_compatible_numpy_array_and_scalars():
	arr = np.array([[1, 2], [3, 4]], dtype=np.float64)
	out = to_json_compatible(arr)
	assert out == [[1.0, 2.0], [3.0, 4.0]]

	sc = np.float32(1.5)
	out2 = to_json_compatible({"a": sc, "b": (1, 2)})
	assert out2 == {"a": 1.5, "b": [1, 2]}


def test_from_json_compatible_nested_lists():
	data = [[1.0, 2.0], [3.0, 4.0]]
	arr = from_json_compatible(data)
	assert isinstance(arr, np.ndarray)
	assert arr.shape == (2, 2)
	assert float(arr[0, 1]) == 2.0


def test_round_trip_mixed_dict():
	payload = {"x": [[1, 2, 3]], "y": [4, 5]}
	enc = to_json_compatible(payload)
	dec = from_json_compatible(enc)
	assert isinstance(dec["x"], np.ndarray)
	assert isinstance(dec["y"], np.ndarray)
	assert dec["x"].shape == (1, 3)
	assert dec["y"].shape == (2,)


def test_toy_dataset_creation(tmp_path: Path = None):
	# Create data directory and toy npy files if missing
	root = Path(__file__).resolve().parents[1]
	data_dir = root / "data"
	data_dir.mkdir(exist_ok=True)
	x_path = data_dir / "toy_dataset.npy"
	y_path = data_dir / "toy_labels.npy"
	if not x_path.exists() or not y_path.exists():
		rng = np.random.default_rng(seed=42)
		x = rng.normal(loc=0.0, scale=1.0, size=(20, 4)).astype(np.float64)
		y = (rng.random(20) > 0.5).astype(np.int64)
		np.save(x_path, x)
		np.save(y_path, y)

	# Validate shapes
	x_loaded = np.load(x_path)
	y_loaded = np.load(y_path)
	assert x_loaded.shape == (20, 4)
	assert y_loaded.shape == (20,)
	assert set(np.unique(y_loaded)).issubset({0, 1})


