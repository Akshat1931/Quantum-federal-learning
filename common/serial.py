from typing import Any, Dict, List, Union

import numpy as np


JsonCompatible = Union[None, bool, int, float, str, List["JsonCompatible"], Dict[str, "JsonCompatible"]]


def to_json_compatible(obj: Any) -> JsonCompatible:
	"""
	Convert numpy-aware Python objects into JSON-compatible structures.
	- numpy.ndarray -> nested lists
	- numpy.generic (np.int64, np.float32, etc.) -> Python scalar via .item()
	- tuples -> lists
	- dicts/lists are processed recursively

	Examples
	--------
	>>> import numpy as np
	>>> from common.serial import to_json_compatible
	>>> to_json_compatible(np.array([[1, 2], [3, 4]], dtype=np.float64))
	[[1.0, 2.0], [3.0, 4.0]]
	>>> to_json_compatible({"a": np.float32(1.5), "b": (1, 2)})
	{'a': 1.5, 'b': [1, 2]}
	"""
	# numpy scalars
	if isinstance(obj, np.generic):
		return obj.item()
	# numpy arrays
	if isinstance(obj, np.ndarray):
		return obj.tolist()
	# dict
	if isinstance(obj, dict):
		return {str(k): to_json_compatible(v) for k, v in obj.items()}
	# list or tuple
	if isinstance(obj, (list, tuple)):
		return [to_json_compatible(v) for v in obj]
	# primitives and None are already JSON-compatible
	return obj  # type: ignore[return-value]


def _is_numeric_sequence(seq: List[Any]) -> bool:
	try:
		for v in seq:
            # Allow nested sequences as numeric if they are sequences themselves
			if isinstance(v, (list, tuple)):
				if not _is_numeric_sequence(list(v)):
					return False
			elif not isinstance(v, (int, float, np.number)):
				return False
		return True
	except Exception:
		return False


def from_json_compatible(obj: JsonCompatible) -> Any:
	"""
	Attempt to convert JSON-compatible objects back into numpy-aware structures.
	- nested lists of numbers -> numpy.ndarray (float64)
	- dicts and primitives are returned as-is (with recursive conversions inside dict/list)

	Examples
	--------
	>>> from common.serial import from_json_compatible
	>>> from_json_compatible([[1.0, 2.0], [3.0, 4.0]])
	array([[1., 2.],
	       [3., 4.]])
	>>> from_json_compatible({'a': [1, 2, 3]})
	{'a': array([1., 2., 3.])}
	"""
	# dict
	if isinstance(obj, dict):
		return {k: from_json_compatible(v) for k, v in obj.items()}
	# list
	if isinstance(obj, list):
		converted = [from_json_compatible(v) for v in obj]
		# If all elements are numeric sequences or scalars, convert to ndarray
		if _is_numeric_sequence([c.tolist() if isinstance(c, np.ndarray) else c for c in converted]):
			return np.asarray(converted, dtype=np.float64)
		return converted
	# primitives remain the same
	return obj


