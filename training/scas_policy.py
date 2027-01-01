"""SCAS sampling, loss allocation and local-gradient budget. No GPU state."""
import math
import numpy as np
import torch

PREFIXES = (1, 3, 5, 7)
DATASETS = ("fs_coco", "sfsd")
MAX_RATIO = .20


def phase(j):
    return (j // 2 - 1) % len(PREFIXES)


def budget(weight, ink, reference):
    # The raw geometric evidence is independent of loss compensation.
    rho = weight.float().sum() / ink.float().sum().clamp_min(1)
    return rho, MAX_RATIO * (rho / reference).clamp(0, 1).sqrt()


class Policy:
    def __init__(self, rows, geometry):
        self.index = geometry.index
        self.count = np.zeros((len(rows), len(PREFIXES)), dtype=np.int32)
        self.groups = [[i for i, row in enumerate(rows) if row["dataset"] == ds]
                       for ds in DATASETS]
        assert list(map(len, self.groups)) == [9024, 8412]
        mass = geometry.w.double().sum(1)
        ink = geometry.ink.double().sum(1)
        means = [(mass[ids].mean().item(), ink[ids].mean().item()) for ids in self.groups]
        fs, sf = [m / n for m, n in means]
        self.fs_factor = math.sqrt(sf / fs)
        self.reference = sum(m for m, _ in means) / sum(n for _, n in means)
        self.config = dict(prefixes=list(PREFIXES), fs_factor=self.fs_factor,
                           rho_ref=self.reference, dataset_rho=[fs, sf],
                           cap=MAX_RATIO, modulation="sqrt_relative_raw",
                           selection="least_total_then_phase_then_batch_order")

    def select(self, names, j):
        def priority(i):
            v = self.count[self.index[names[i]]]
            return v.sum(), v[phase(j)], i
        return [i for start in (0, 6)
                for i in sorted(range(start, start + 6), key=priority)[:2]]

    def record(self, names, j):
        ids = [self.index[name] for name in names]
        assert len(set(ids)) == 4
        self.count[ids, phase(j)] += 1

    def loss_weights(self, raw):
        weight = raw.clone()
        weight[:2] *= self.fs_factor
        return weight

    def state(self):
        return torch.from_numpy(self.count.copy())

    def restore(self, saved):
        assert saved.shape == self.count.shape and saved.dtype == torch.int32
        assert saved.min() >= 0
        self.count[:] = saved.numpy()

    def coverage(self):
        result = {}
        for ds, ids in zip(DATASETS, self.groups):
            v = self.count[ids]
            totals = v.sum(1)
            result[ds] = dict(histogram=np.bincount(totals).tolist(),
                              by_phase=v.sum(0).tolist(), unique=int((totals > 0).sum()))
        return result
