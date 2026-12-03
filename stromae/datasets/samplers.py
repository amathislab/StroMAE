"""
General-purpose distributed samplers.
"""

import re

import torch
from torch.utils.data import Sampler


class DistributedBalancingSampler(Sampler):
    """Distributed sampler with inverse-frequency class balancing.

    Wraps a dataset and draws samples proportional to per-sample weights
    computed by the dataset's ``_compute_class_weights`` (or falls back to
    uniform weights).  Designed for multi-GPU training: each rank receives
    every ``num_replicas``-th index from the sampled sequence.
    """

    def __init__(self, dataset, num_replicas=1, rank=0, replacement=True,
                 smoothing_factor=1e-3, shuffle=True):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.replacement = replacement
        # smoothing_factor caps how hard the rarest classes are oversampled: a
        # class weight is N/(freq + smoothing_factor*N), so the maximum boost is
        # ~1/smoothing_factor. The MammAlps paper uses 1e-3; much smaller values
        # (e.g. 1e-5) let a 5-example class dominate the batch.
        self.smoothing_factor = smoothing_factor
        self.shuffle = shuffle
        self.epoch = 0
        self.weights = self._compute_weights()

    @staticmethod
    def _labels_of(raw, metric):
        """Split a CSV cell into its class labels.

        multiclass -> the single value; multilabel -> the ';'/','-separated
        tokens, dropping empty and 'none' padding (matches the label handling
        in generic_dataset._compute_class_weights).
        """
        raw = str(raw).strip()
        if not raw:
            return []
        if metric == 'multilabel':
            return [t.strip() for t in re.split(r'[;,]', raw)
                    if t.strip() and t.strip().lower() != 'none']
        return [raw]

    def _compute_weights(self):
        """Per-sample weight = sum of inverse class frequencies over ALL labels
        the sample carries, across every head — the MammAlps paper's scheme.

        Per class: weight = N / (freq + smoothing_factor*N)  (full inverse
        frequency, capped by the smoothing term). Per sample: sum of those
        weights over every active label in every head, so a clip is oversampled
        whenever it contains a rare label in ANY head (rare species, activity,
        or action) — not just a rare action string, as the previous
        first-head-only version did. Finally normalise by the max (cosmetic for
        multinomial; kept to mirror the reference implementation).
        """
        if not hasattr(self.dataset, 'samples') or not hasattr(self.dataset, 'heads_mapping'):
            return torch.ones(len(self.dataset))

        samples = self.dataset.samples
        n = len(samples)
        if n == 0:
            return torch.ones(0)

        eps = self.smoothing_factor * n
        # column + metric per head, and per-class weight N/(freq + eps)
        head_info = {}
        for head_name, info in self.dataset.heads_mapping.items():
            col = info.get('csv_column', head_name)
            metric = info.get('metric', 'multiclass')
            freq = {}
            for s in samples:
                for lab in self._labels_of(s.get(col, ''), metric):
                    freq[lab] = freq.get(lab, 0) + 1
            class_w = {lab: n / (f + eps) for lab, f in freq.items()}
            head_info[head_name] = (col, metric, class_w)

        weights = []
        for s in samples:
            w = 0.0
            for col, metric, class_w in head_info.values():
                for lab in self._labels_of(s.get(col, ''), metric):
                    w += class_w.get(lab, 0.0)
            weights.append(w)

        weights = torch.tensor(weights, dtype=torch.float)
        max_w = weights.max()
        if max_w > 0:
            weights = weights / max_w
        return weights

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.replacement:
            sampled_indices = torch.multinomial(
                self.weights.float(),
                len(self.dataset),
                replacement=True,
            ).tolist()
        else:
            sampled_indices = indices
        sampled_indices = sampled_indices[self.rank::self.num_replicas]
        return iter(sampled_indices)

    def __len__(self):
        return len(self.dataset) // self.num_replicas

    def set_epoch(self, epoch):
        self.epoch = epoch
