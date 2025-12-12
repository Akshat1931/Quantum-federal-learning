import os
from typing import List

import numpy as np
import pytest

from common.fed import fedavg


def test_fedavg_simple_vectors():
	a = [1.0, 3.0, 5.0]
	b = [3.0, 5.0, 7.0]
	out = fedavg([a, b])
	assert out == [2.0, 4.0, 6.0]


def test_fedavg_nested_matrices():
	a = [[1.0, 2.0], [3.0, 4.0]]
	b = [[3.0, 4.0], [5.0, 6.0]]
	out = fedavg([a, b])
	assert out == [[2.0, 3.0], [4.0, 5.0]]


def test_fedavg_numpy_and_lists_mixed():
	a = np.array([[1.0, 2.0], [3.0, 4.0]])
	b = [[3.0, 4.0], [5.0, 6.0]]
	out = fedavg([a, b])
	assert out == [[2.0, 3.0], [4.0, 5.0]]


def test_fedavg_shape_mismatch_raises():
	a = [1.0, 2.0, 3.0]
	b = [[1.0, 2.0, 3.0]]  # different rank/shape
	with pytest.raises(ValueError):
		_ = fedavg([a, b])


