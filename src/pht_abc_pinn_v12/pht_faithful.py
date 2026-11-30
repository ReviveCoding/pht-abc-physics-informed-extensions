"""Faithful architecture scaffold for the published three-stage PHT method.

This module encodes the method-level contracts stated in Bae & Xi (RESS 2022):
reference-unit selection by the longest trajectories, last-PHT temporal re-indexing,
and the common LSTM(35)-FNN(50)-FNN(1) engine architecture. It is not a trained
reproduction until the approved C-MAPSS data and the original training protocol are
run under repeated seeds.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class PHTEngineConfig:
    input_size: int
    hidden_size: int = 35
    dense_size: int = 50
    dropout: float = 0.5
    output_size: int = 1
    rul_cap: float = 120.0
    reference_fraction: float = 0.40


class PHTLSTMRegressor(nn.Module):
    """LSTM -> linear(50) -> dropout -> linear(1), matching the paper's engine table."""
    def __init__(self, config: PHTEngineConfig):
        super().__init__()
        self.config = config
        self.lstm = nn.LSTM(config.input_size, config.hidden_size, batch_first=True)
        self.fc1 = nn.Linear(config.hidden_size, config.dense_size)
        self.dropout = nn.Dropout(config.dropout)
        self.fc2 = nn.Linear(config.dense_size, config.output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x)
        z = self.fc1(h)
        z = self.dropout(z)
        return self.fc2(z)


def select_reference_units(lengths, fraction: float):
    """Return indices of the longest fraction of training trajectories."""
    a = np.asarray(lengths, dtype=float)
    if a.ndim != 1 or len(a) == 0:
        raise ValueError('lengths must be a non-empty vector')
    if not 0 < fraction <= 1:
        raise ValueError('fraction must be in (0, 1]')
    n = max(1, int(np.ceil(len(a) * fraction)))
    return np.argsort(-a, kind='stable')[:n]


def reindex_from_last_pht(last_pht, labeled_times):
    """Apply PHT(i,j)=PHT(i,last)-[LT(i,last)-LT(i,j)] for one or many units."""
    t = np.asarray(labeled_times, dtype=float)
    lp = np.asarray(last_pht, dtype=float)
    if t.ndim == 1:
        if lp.size != 1:
            raise ValueError('scalar last_pht required for one trajectory')
        return float(lp.reshape(-1)[0]) - (t[-1] - t)
    if t.ndim != 2 or lp.reshape(-1).shape[0] != t.shape[0]:
        raise ValueError('batch dimensions must agree')
    return lp.reshape(-1, 1) - (t[:, -1:] - t)


def piecewise_rul(labeled_times, failure_times, cap: float = 120.0):
    """Standard capped C-MAPSS RUL target used by the paper."""
    t = np.asarray(labeled_times, dtype=float)
    f = np.asarray(failure_times, dtype=float)
    if t.ndim == 1:
        return np.minimum(cap, float(f.reshape(-1)[0]) - t)
    return np.minimum(cap, f.reshape(-1, 1) - t)


@dataclass
class ThreeStagePHT:
    """Container preserving the three distinct networks and their input contracts."""
    network1_reference_sensor_rul_to_lt: PHTLSTMRegressor
    network2_sensor_to_pht: PHTLSTMRegressor
    network3_sensor_pht_to_rul: PHTLSTMRegressor

    @classmethod
    def build(cls, sensor_features: int, config_overrides: dict | None = None):
        kw = dict(config_overrides or {})
        n1 = PHTLSTMRegressor(PHTEngineConfig(sensor_features + 1, **kw))
        n2 = PHTLSTMRegressor(PHTEngineConfig(sensor_features, **kw))
        n3 = PHTLSTMRegressor(PHTEngineConfig(sensor_features + 1, **kw))
        return cls(n1, n2, n3)
