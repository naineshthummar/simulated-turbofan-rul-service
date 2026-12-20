import math

import numpy as np
import pytest
import torch

from predictive_intelligence.data import dataset_id
from predictive_intelligence.model import Normalizer, endpoint_metrics, predict


def test_endpoint_score_sign_and_sum():
    metrics = endpoint_metrics([-13, 10, 0])
    assert metrics['nasa_score'] == pytest.approx(2 * math.expm1(1))
    assert metrics['endpoint_rmse'] == pytest.approx(math.sqrt(269 / 3))
    assert metrics['endpoint_mae'] == pytest.approx(23 / 3)


def test_service_bounds():
    norm = Normalizer(np.zeros(63), np.ones(63))
    values = predict(lambda x: torch.tensor([-1., .5, 2.]), norm, np.zeros((3, 63)))
    np.testing.assert_array_equal(values, [0, 50, 125])


def test_fd002_selection_rejects_mixed_directory(tmp_path):
    (tmp_path / 'train_FD002.txt').touch()
    assert dataset_id(tmp_path) == 'FD002'
    (tmp_path / 'train_FD001.txt').touch()
    with pytest.raises(ValueError):
        dataset_id(tmp_path)
