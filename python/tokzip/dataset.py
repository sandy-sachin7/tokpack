"""PyTorch Dataset backed by random-access ``.tzp`` shards."""

from __future__ import annotations

import bisect
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from . import TzpShard


class TzpDataset(Dataset[Any]):
    """Fixed-length token sequence dataset backed by one or more ``.tzp`` shards."""

    def __init__(
        self,
        shard_paths: Sequence[str | os.PathLike[str]],
        seq_len: int,
        *,
        return_dict: bool = False,
    ) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")
        if isinstance(shard_paths, (str, bytes, os.PathLike)):
            raise TypeError(
                "shard_paths must be a sequence of paths, not a single path"
            )
        self.seq_len = seq_len
        self.return_dict = return_dict
        self._shard_paths = [os.fspath(p) for p in shard_paths]

        self._cum_samples: list[int] = []
        total = 0
        for path in self._shard_paths:
            shard = TzpShard(path)
            total += shard.total_tokens // seq_len
            self._cum_samples.append(total)

        self._total_samples = total
        self._shards: list[TzpShard | None] = [None] * len(self._shard_paths)
        self._pid = os.getpid()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # Re-open mmap readers lazily inside each DataLoader worker process.
        state["_shards"] = [None] * len(self._shard_paths)
        return state

    def __len__(self) -> int:
        return self._total_samples

    def _get_shard(self, shard_idx: int) -> TzpShard:
        pid = os.getpid()
        if pid != self._pid:
            self._shards = [None] * len(self._shard_paths)
            self._pid = pid
        shard = self._shards[shard_idx]
        if shard is None:
            shard = TzpShard(self._shard_paths[shard_idx])
            self._shards[shard_idx] = shard
        return shard

    def __getitem__(self, idx: int) -> torch.Tensor | dict[str, torch.Tensor]:
        if idx < 0:
            idx += self._total_samples
        if idx < 0 or idx >= self._total_samples:
            raise IndexError(f"sample index {idx} out of range [0, {self._total_samples})")

        shard_idx = bisect.bisect_right(self._cum_samples, idx)
        prev_cum = 0 if shard_idx == 0 else self._cum_samples[shard_idx - 1]
        local_idx = idx - prev_cum
        start_tok = local_idx * self.seq_len

        tokens = self._get_shard(shard_idx).read_range(start_tok, self.seq_len)
        tensor = torch.from_numpy(tokens.astype(np.int64))
        if self.return_dict:
            return {"input_ids": tensor, "labels": tensor}
        return tensor
