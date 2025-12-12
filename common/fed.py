from typing import Iterable, List, Sequence, Tuple

import numpy as np


def _shape_of(obj: Sequence) -> Tuple[int, ...]:
	"""Return the numpy-like shape of a nested list/array without mutating it."""
	arr = np.asarray(obj, dtype=object)
	try:
		# When lists are uniform, numpy infers a numeric dtype and proper shape.
		# If ragged, we fall back to object dtype shape via a manual walk.
		numeric_arr = np.asarray(obj)
		return numeric_arr.shape
	except Exception:
		pass
	# Fallback: compute shape manually for ragged lists
	shape: List[int] = []
	current = obj
	while isinstance(current, (list, tuple)) and len(current) > 0:
		shape.append(len(current))
		current = current[0]
	return tuple(shape)


def fedavg(weights_list: List[Iterable]) -> List:
	"""
	Compute element-wise Federated Averaging across multiple client weight tensors.
	Accepts nested lists or numpy arrays, returns averaged weights as nested lists.

	Parameters
	----------
	weights_list: List[Iterable]
		List of client weights, each either a numpy array or nested lists. All must share the same shape.

	Returns
	-------
	List
		Averaged weights converted to nested Python lists.

	Raises
	------
	ValueError
		If the list is empty or if any weight tensor has a shape incompatible with the others.

	Examples
	--------
	>>> from common.fed import fedavg
	>>> fedavg([[[1, 3]], [[3, 5]]])
	[[2.0, 4.0]]
	>>> import numpy as np
	>>> fedavg([np.array([1.0, 2.0]), np.array([3.0, 4.0])])
	[2.0, 3.0]
	"""
	if not weights_list:
		raise ValueError("fedavg requires at least one set of weights.")

	# Normalize to float64 numpy arrays and validate shapes
	arrays = [np.asarray(w, dtype=np.float64) for w in weights_list]
	ref_shape = arrays[0].shape
	mismatch = [(i, a.shape) for i, a in enumerate(arrays) if a.shape != ref_shape]
	if mismatch:
		shape_details = ", ".join([f"idx={i} shape={s}" for i, s in mismatch])
		raise ValueError(
			f"All weight tensors must have identical shape. Expected {ref_shape}; mismatches: {shape_details}"
		)

	stacked = np.stack(arrays, axis=0)  # (num_clients, ...)
	avg = stacked.mean(axis=0)
	return avg.tolist()


