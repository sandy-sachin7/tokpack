"""Deterministic distributed pretraining data engine for ``.tpk`` shards."""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from typing import Any, Literal
import urllib.parse

import numpy as np

from . import TpkShard
from .remote import RemoteBackend, RemoteTpkShard, open_remote

_MASK64 = (1 << 64) - 1
_REMOTE_SCHEMES = frozenset({"s3", "gs", "r2", "http", "https", "file"})
_STATE_VERSION = 1
_MIX_BLOCK_SIZE = 100
_FEISTEL_ROUNDS = 4

LoaderMode = Literal["fsl", "packed"]


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _derive_round_keys(
    seed: int,
    epoch: int,
    source_idx: int,
    num_rounds: int = _FEISTEL_ROUNDS,
) -> tuple[int, ...]:
    h = _splitmix64(seed & _MASK64)
    h = _splitmix64(h ^ (epoch & _MASK64))
    h = _splitmix64(h ^ (source_idx & _MASK64))
    keys: list[int] = []
    for i in range(num_rounds):
        h = _splitmix64(h ^ (0xA5A5A5A5A5A5A5A5 + i))
        keys.append(h)
    return tuple(keys)


def feistel_permute(
    index: int,
    n: int,
    seed: int,
    epoch: int,
    source_idx: int = 0,
) -> int:
    """O(1)-memory bijective permutation of ``index`` in ``[0, n)``.

    Uses a balanced Feistel network with SplitMix64 round function and
    cycle-walking over ``[0, 2^(2*half))`` keyed by ``(seed, epoch, source_idx)``.
    """
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if index < 0 or index >= n:
        raise IndexError(f"index {index} out of range [0, {n})")
    if n == 1:
        return 0

    half = max(1, ((n - 1).bit_length() + 1) // 2)
    mask = (1 << half) - 1
    keys = _derive_round_keys(seed, epoch, source_idx)

    y = index
    while True:
        left = y >> half
        right = y & mask
        for key in keys:
            new_right = left ^ (_splitmix64(right ^ key) & mask)
            left = right
            right = new_right
        y = (left << half) | right
        if y < n:
            return y


def _is_remote_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme.lower() in _REMOTE_SCHEMES


def _validate_int(name: str, value: Any, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


@dataclass(frozen=True)
class TpkMixSource:
    """Weighted collection of ``.tpk`` shard paths or remote URLs."""

    name: str
    urls: Sequence[str]
    weight: float = 1.0


class _SourceState:
    """Opened shards and cumulative index tables for one :class:`TpkMixSource`."""

    def __init__(
        self,
        source: TpkMixSource,
        *,
        seq_len: int,
        mode: LoaderMode,
        cache_blocks: int,
        backend: RemoteBackend,
    ) -> None:
        self.name = source.name
        self.weight = float(source.weight)
        self.urls = [os.fspath(u) for u in source.urls]
        self.shards: list[TpkShard | RemoteTpkShard] = []
        self.is_remote: list[bool] = []
        self.cum_windows: list[int] = []
        self.cum_docs: list[int] = []

        total_windows = 0
        total_docs = 0
        try:
            for url in self.urls:
                if _is_remote_url(url):
                    shard: TpkShard | RemoteTpkShard = open_remote(
                        url,
                        cache_blocks=cache_blocks,
                        backend=backend,
                    )
                    remote_flag = True
                else:
                    shard = TpkShard(url)
                    remote_flag = False
                self.shards.append(shard)
                self.is_remote.append(remote_flag)

                if mode == "packed":
                    dc = shard.doc_count
                    if dc is None:
                        raise ValueError(
                            f"shard {url!r} in source {self.name!r} lacks DOC1 "
                            "document index required for mode='packed'"
                        )
                    total_docs += dc
                    self.cum_docs.append(total_docs)
                else:
                    total_windows += shard.total_tokens // seq_len
                    self.cum_windows.append(total_windows)
        except Exception:
            self.close()
            raise

        self.total_windows = total_windows
        self.total_docs = total_docs
        self._seq_len = seq_len
        self._cached_doc_key: tuple[int, int] | None = None
        self._cached_doc_arr: np.ndarray | None = None

        if mode == "fsl" and self.total_windows < 1:
            self.close()
            raise ValueError(
                f"source {self.name!r} has fewer than seq_len={seq_len} tokens "
                "across its shards"
            )
        if mode == "packed" and self.total_docs < 1:
            self.close()
            raise ValueError(
                f"source {self.name!r} has zero documents across its shards"
            )

    def window_location(self, global_window_idx: int) -> tuple[int, int, int]:
        """Return ``(shard_idx, start_tok, end_tok)`` for a flat window index."""
        shard_idx = bisect.bisect_right(self.cum_windows, global_window_idx)
        prev = 0 if shard_idx == 0 else self.cum_windows[shard_idx - 1]
        local_idx = global_window_idx - prev
        start_tok = local_idx * self._seq_len
        return shard_idx, start_tok, start_tok + self._seq_len

    def doc_location(self, global_doc_idx: int) -> tuple[int, int]:
        """Return ``(shard_idx, local_doc_idx)`` for a flat document index."""
        shard_idx = bisect.bisect_right(self.cum_docs, global_doc_idx)
        prev = 0 if shard_idx == 0 else self.cum_docs[shard_idx - 1]
        return shard_idx, global_doc_idx - prev

    def read_doc_effective(
        self,
        shard_idx: int,
        local_doc_idx: int,
        eos_token_id: int | None,
    ) -> np.ndarray:
        key = (shard_idx, local_doc_idx)
        if self._cached_doc_key == key and self._cached_doc_arr is not None:
            return self._cached_doc_arr

        arr = self.shards[shard_idx].read_doc(local_doc_idx)
        arr_i64 = np.asarray(arr, dtype=np.int64)
        if eos_token_id is not None and (
            arr_i64.size == 0 or int(arr_i64[-1]) != eos_token_id
        ):
            arr_i64 = np.append(arr_i64, eos_token_id)

        self._cached_doc_key = key
        self._cached_doc_arr = arr_i64
        return arr_i64

    def close(self) -> None:
        for shard, remote_flag in zip(self.shards, self.is_remote):
            if remote_flag:
                try:
                    shard.close()  # type: ignore[union-attr]
                except Exception:
                    pass
        self.shards.clear()
        self.is_remote.clear()
        self._cached_doc_key = None
        self._cached_doc_arr = None


def _build_mix_block(weights: Sequence[float], block_size: int) -> list[int]:
    """Allocate exact integer counts per block via largest-remainder method."""
    total_w = sum(weights)
    exact = [w / total_w * block_size for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    remainder = block_size - sum(floors)
    frac_order = sorted(
        range(len(weights)),
        key=lambda i: (exact[i] - floors[i], -i),
        reverse=True,
    )
    for i in range(remainder):
        floors[frac_order[i]] += 1
    block: list[int] = []
    for src_idx, count in enumerate(floors):
        block.extend([src_idx] * count)
    return block


class DistributedTpkLoader:
    """Deterministic multi-source distributed pretraining loader for ``.tpk`` shards.

    Features:
    - O(1)-memory bijective Feistel cycle-walking permutation keyed by ``(seed, epoch, source_idx)``.
    - Zero-communication multi-rank sharding across ``(rank, world_size)``.
    - Deterministic weighted source mixing with bounded discrepancy.
    - Background range prefetching on remote shards (``prefetch_batches``).
    - ``mode="fsl"`` yields ``{"input_ids": LongTensor(batch_size, seq_len), "source_ids": IntTensor(batch_size)}``.
    - ``mode="packed"`` packs embedded ``DOC1`` documents greedily into exact ``seq_len``
      sequences and yields ``{"input_ids", "doc_ids", "cu_seqlens", "source_ids"}``.
      When ``eos_token_id`` is provided, it is appended to any document whose
      final token is not already ``eos_token_id``.
    - Exact mid-epoch checkpointing via ``state_dict()`` / ``load_state_dict()``.
    """

    def __init__(
        self,
        sources: Sequence[TpkMixSource],
        *,
        seq_len: int,
        batch_size: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        mode: LoaderMode = "fsl",
        prefetch_batches: int = 4,
        cache_blocks: int = 64,
        backend: RemoteBackend = "auto",
        eos_token_id: int | None = None,
    ) -> None:
        self._seq_len = _validate_int("seq_len", seq_len, min_value=1)
        self._batch_size = _validate_int("batch_size", batch_size, min_value=1)
        self._world_size = _validate_int("world_size", world_size, min_value=1)
        self._rank = _validate_int("rank", rank, min_value=0)
        if self._rank >= self._world_size:
            raise ValueError(
                f"rank ({self._rank}) must be < world_size ({self._world_size})"
            )
        self._seed = _validate_int("seed", seed)
        if mode not in ("fsl", "packed"):
            raise ValueError(f"unsupported mode {mode!r}; expected 'fsl' or 'packed'")
        self._mode: LoaderMode = mode
        self._prefetch_batches = _validate_int(
            "prefetch_batches", prefetch_batches, min_value=0
        )
        self._cache_blocks = _validate_int("cache_blocks", cache_blocks, min_value=0)
        if backend not in ("auto", "rust", "python"):
            raise ValueError(
                f"unsupported backend {backend!r}; expected 'auto', 'rust', or 'python'"
            )
        self._backend: RemoteBackend = backend
        if eos_token_id is not None:
            self._eos_token_id: int | None = _validate_int(
                "eos_token_id", eos_token_id, min_value=0
            )
        else:
            self._eos_token_id = None

        if not sources:
            raise ValueError("sources must be a non-empty sequence of TpkMixSource")

        seen_names: set[str] = set()
        weights: list[float] = []
        for src in sources:
            if not isinstance(src, TpkMixSource):
                raise TypeError(
                    f"expected TpkMixSource, got {type(src).__name__}"
                )
            if not isinstance(src.name, str) or not src.name:
                raise ValueError("source name must be a non-empty string")
            if src.name in seen_names:
                raise ValueError(f"duplicate source name: {src.name!r}")
            seen_names.add(src.name)
            if isinstance(src.urls, (str, bytes, os.PathLike)) or not src.urls:
                raise ValueError(
                    f"source {src.name!r} urls must be a non-empty sequence of paths/URLs"
                )
            if (
                isinstance(src.weight, bool)
                or not isinstance(src.weight, (int, float))
                or not math.isfinite(src.weight)
                or src.weight <= 0
            ):
                raise ValueError(
                    f"source {src.name!r} weight must be a finite positive number, "
                    f"got {src.weight!r}"
                )
            weights.append(float(src.weight))

        total_w = sum(weights)
        self._norm_weights = [w / total_w for w in weights]
        self._cum_weights: list[float] = []
        acc = 0.0
        for w in self._norm_weights:
            acc += w
            self._cum_weights.append(acc)
        self._cum_weights[-1] = 1.0

        self._use_block_mix = all(
            w * _MIX_BLOCK_SIZE >= 1.0 for w in self._norm_weights
        )
        self._mix_block: list[int] = (
            _build_mix_block(self._norm_weights, _MIX_BLOCK_SIZE)
            if self._use_block_mix
            else []
        )

        self._sources: list[_SourceState] = []
        try:
            for src in sources:
                self._sources.append(
                    _SourceState(
                        src,
                        seq_len=self._seq_len,
                        mode=self._mode,
                        cache_blocks=self._cache_blocks,
                        backend=self._backend,
                    )
                )
        except Exception:
            self.close()
            raise

        self._global_step = 0
        self._fsl_cursors: list[int] = [0] * len(self._sources)
        self._packed_cursors: list[tuple[int, int]] = [(0, 0)] * len(self._sources)
        self._closed = False
        shard_manifests = []
        for src in self._sources:
            src_entries = []
            for sh in src.shards:
                doc_bounds_hash: str | None = None
                if sh.doc_count is not None:
                    rust_doc_sha = getattr(sh, "doc_index_sha256", None)
                    if rust_doc_sha is not None:
                        doc_bounds_hash = rust_doc_sha[:16]
                    else:
                        h_docs = hashlib.sha256()
                        for d_i in range(sh.doc_count):
                            ds, de = sh.doc_range(d_i)
                            h_docs.update(f"{ds}:{de},".encode("ascii"))
                        doc_bounds_hash = h_docs.hexdigest()[:16]
                src_entries.append(
                    [sh.sha256, sh.total_tokens, sh.doc_count, doc_bounds_hash]
                )
            shard_manifests.append([src.name, src.weight, src_entries])

        fp_payload = json.dumps(
            [
                self._mode,
                self._seq_len,
                self._batch_size,
                self._eos_token_id,
                shard_manifests,
            ],
            separators=(",", ":"),
        ).encode("utf-8")
        self._config_hash = hashlib.sha256(fp_payload).hexdigest()[:16]

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def mode(self) -> LoaderMode:
        return self._mode

    @property
    def global_step(self) -> int:
        return self._global_step

    @property
    def source_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self._sources)

    def source_for_step(self, step: int) -> int:
        """Deterministically map a global step index to a source index."""
        if len(self._sources) == 1:
            return 0
        if self._use_block_mix:
            block_idx, offset = divmod(step, _MIX_BLOCK_SIZE)
            perm = feistel_permute(
                offset,
                _MIX_BLOCK_SIZE,
                self._seed,
                block_idx,
                source_idx=0x4D4958,
            )
            return self._mix_block[perm]
        h = _splitmix64(_splitmix64(self._seed & _MASK64) ^ (step & _MASK64))
        u = (h >> 11) / (1 << 53)
        return min(bisect.bisect_right(self._cum_weights, u), len(self._sources) - 1)

    def _current_epoch(self) -> int:
        if self._mode == "fsl":
            return min(
                self._fsl_cursors[i] // self._sources[i].total_windows
                for i in range(len(self._sources))
            )
        return min(
            (self._packed_cursors[i][0] * self._world_size + self._rank)
            // self._sources[i].total_docs
            for i in range(len(self._sources))
        )

    def _fsl_perm_window(self, source_idx: int, slot: int) -> int:
        n = self._sources[source_idx].total_windows
        epoch_s, pos_s = divmod(slot, n)
        return feistel_permute(pos_s, n, self._seed, epoch_s, source_idx)

    def _packed_perm_doc(self, source_idx: int, doc_cursor: int) -> int:
        n = self._sources[source_idx].total_docs
        slot = doc_cursor * self._world_size + self._rank
        epoch_s, pos_s = divmod(slot, n)
        return feistel_permute(pos_s, n, self._seed, epoch_s, source_idx)

    def _prefetch_ahead(self, current_step: int) -> None:
        if self._prefetch_batches <= 0:
            return
        pending: dict[tuple[int, int], list[tuple[int, int]]] = {}

        if self._mode == "fsl":
            sim_cursors = list(self._fsl_cursors)
            for s in range(1, self._prefetch_batches + 1):
                src_idx = self.source_for_step(current_step + s)
                base = sim_cursors[src_idx]
                src_state = self._sources[src_idx]
                if any(src_state.is_remote):
                    for b in range(self._batch_size):
                        slot = base + self._rank * self._batch_size + b
                        w_idx = self._fsl_perm_window(src_idx, slot)
                        shard_idx, start_tok, end_tok = src_state.window_location(w_idx)
                        if src_state.is_remote[shard_idx]:
                            pending.setdefault((src_idx, shard_idx), []).append(
                                (start_tok, end_tok)
                            )
                sim_cursors[src_idx] = base + self._world_size * self._batch_size
        else:
            sim_cursors = list(self._packed_cursors)
            for s in range(1, self._prefetch_batches + 1):
                src_idx = self.source_for_step(current_step + s)
                src_state = self._sources[src_idx]
                if not any(src_state.is_remote):
                    continue
                doc_cursor, doc_offset = sim_cursors[src_idx]
                tokens_needed = self._batch_size * self._seq_len
                while tokens_needed > 0:
                    d_idx = self._packed_perm_doc(src_idx, doc_cursor)
                    shard_idx, local_doc_idx = src_state.doc_location(d_idx)
                    start_tok, end_tok = src_state.shards[shard_idx].doc_range(
                        local_doc_idx
                    )
                    if src_state.is_remote[shard_idx]:
                        pending.setdefault((src_idx, shard_idx), []).append(
                            (start_tok, end_tok)
                        )
                    # Raw doc length is a strict lower bound on effective length (with or
                    # without appended EOS), so advancing by raw_len guarantees 0 missed docs.
                    doc_len = end_tok - start_tok
                    remaining_doc = doc_len - doc_offset
                    if remaining_doc <= 0:
                        doc_cursor += 1
                        doc_offset = 0
                        continue
                    take = min(tokens_needed, remaining_doc)
                    tokens_needed -= take
                    doc_offset += take
                    if doc_offset >= doc_len:
                        doc_cursor += 1
                        doc_offset = 0
                sim_cursors[src_idx] = (doc_cursor, doc_offset)

        for (src_idx, shard_idx), ranges in pending.items():
            shard = self._sources[src_idx].shards[shard_idx]
            shard.prefetch_ranges(ranges, wait=False)  # type: ignore[union-attr]

    def _next_fsl_batch(self, src_idx: int) -> dict[str, Any]:
        import torch

        src_state = self._sources[src_idx]
        cursor = self._fsl_cursors[src_idx]
        batch_np = np.empty((self._batch_size, self._seq_len), dtype=np.int64)

        for b in range(self._batch_size):
            slot = cursor + self._rank * self._batch_size + b
            w_idx = self._fsl_perm_window(src_idx, slot)
            shard_idx, start_tok, _ = src_state.window_location(w_idx)
            tokens = src_state.shards[shard_idx].read_range(start_tok, self._seq_len)
            batch_np[b] = tokens

        self._fsl_cursors[src_idx] = cursor + self._world_size * self._batch_size
        self._global_step += 1
        return {
            "input_ids": torch.from_numpy(batch_np),
            "source_ids": torch.full((self._batch_size,), src_idx, dtype=torch.int32),
        }

    def _next_packed_batch(self, src_idx: int) -> dict[str, Any]:
        import torch

        src_state = self._sources[src_idx]
        doc_cursor, doc_offset = self._packed_cursors[src_idx]

        input_np = np.empty((self._batch_size, self._seq_len), dtype=np.int64)
        doc_ids_np = np.empty((self._batch_size, self._seq_len), dtype=np.int32)
        cu_seqlens: list[torch.Tensor] = []

        for b in range(self._batch_size):
            pos = 0
            seg_id = 0
            cu_list = [0]
            while pos < self._seq_len:
                d_idx = self._packed_perm_doc(src_idx, doc_cursor)
                shard_idx, local_doc_idx = src_state.doc_location(d_idx)
                doc_tokens = src_state.read_doc_effective(
                    shard_idx, local_doc_idx, self._eos_token_id
                )
                remaining_doc = int(doc_tokens.size) - doc_offset
                if remaining_doc <= 0:
                    doc_cursor += 1
                    doc_offset = 0
                    continue
                take = min(self._seq_len - pos, remaining_doc)
                input_np[b, pos : pos + take] = doc_tokens[
                    doc_offset : doc_offset + take
                ]
                doc_ids_np[b, pos : pos + take] = seg_id
                pos += take
                doc_offset += take
                seg_id += 1
                cu_list.append(pos)
                if doc_offset >= int(doc_tokens.size):
                    doc_cursor += 1
                    doc_offset = 0

            cu_seqlens.append(torch.tensor(cu_list, dtype=torch.int32))

        self._packed_cursors[src_idx] = (doc_cursor, doc_offset)
        self._global_step += 1
        return {
            "input_ids": torch.from_numpy(input_np),
            "doc_ids": torch.from_numpy(doc_ids_np),
            "cu_seqlens": cu_seqlens,
            "source_ids": torch.full((self._batch_size,), src_idx, dtype=torch.int32),
        }

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot (typically < 1 KB for standard multi-source mixes) for bit-exact resume."""
        if self._mode == "fsl":
            cursors: dict[str, Any] = {
                src.name: int(self._fsl_cursors[i])
                for i, src in enumerate(self._sources)
            }
        else:
            cursors = {
                src.name: [int(self._packed_cursors[i][0]), int(self._packed_cursors[i][1])]
                for i, src in enumerate(self._sources)
            }
        return {
            "version": _STATE_VERSION,
            "config_hash": self._config_hash,
            "seed": self._seed,
            "epoch": self._current_epoch(),
            "global_step": self._global_step,
            "source_cursors": cursors,
            "rank": self._rank,
            "world_size": self._world_size,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact loader position from a snapshot returned by :meth:`state_dict`."""
        if not isinstance(state, dict):
            raise ValueError(f"state must be a dict, got {type(state).__name__}")
        if state.get("version") != _STATE_VERSION:
            raise ValueError(
                f"unsupported state version: {state.get('version')!r} "
                f"(expected {_STATE_VERSION})"
            )
        if state.get("config_hash") != self._config_hash:
            raise ValueError(
                f"state config_hash {state.get('config_hash')!r} does not match "
                f"loader config_hash {self._config_hash!r}"
            )
        if state.get("seed") != self._seed:
            raise ValueError(
                f"state seed {state.get('seed')!r} does not match loader seed {self._seed!r}"
            )
        if state.get("rank") != self._rank or state.get("world_size") != self._world_size:
            raise ValueError(
                f"state (rank={state.get('rank')!r}, world_size={state.get('world_size')!r}) "
                f"does not match loader (rank={self._rank}, world_size={self._world_size})"
            )
        global_step = _validate_int("global_step", state.get("global_step"), min_value=0)
        raw_cursors = state.get("source_cursors")
        if not isinstance(raw_cursors, dict):
            raise ValueError("state source_cursors must be a dict")
        expected_names = {s.name for s in self._sources}
        if set(raw_cursors.keys()) != expected_names:
            raise ValueError(
                f"state source_cursors keys {sorted(raw_cursors.keys())} "
                f"do not match loader sources {sorted(expected_names)}"
            )

        if self._mode == "fsl":
            new_fsl: list[int] = []
            for src in self._sources:
                c = _validate_int(
                    f"source_cursors[{src.name!r}]", raw_cursors[src.name], min_value=0
                )
                new_fsl.append(c)
            self._fsl_cursors = new_fsl
        else:
            new_packed: list[tuple[int, int]] = []
            for src in self._sources:
                pair = raw_cursors[src.name]
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(
                        f"source_cursors[{src.name!r}] must be [doc_cursor, doc_offset]"
                    )
                dc = _validate_int(
                    f"source_cursors[{src.name!r}][0]", pair[0], min_value=0
                )
                do = _validate_int(
                    f"source_cursors[{src.name!r}][1]", pair[1], min_value=0
                )
                new_packed.append((dc, do))
            self._packed_cursors = new_packed

        self._global_step = global_step

    def __iter__(self) -> DistributedTpkLoader:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._closed:
            raise ValueError("cannot iterate over a closed DistributedTpkLoader")
        step = self._global_step
        src_idx = self.source_for_step(step)
        if self._mode == "fsl":
            batch = self._next_fsl_batch(src_idx)
        else:
            batch = self._next_packed_batch(src_idx)
        self._prefetch_ahead(step)
        return batch

    def close(self) -> None:
        self._closed = True
        for src in self._sources:
            src.close()

    def __enter__(self) -> DistributedTpkLoader:
        if self._closed:
            raise ValueError("cannot enter a closed DistributedTpkLoader")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"DistributedTpkLoader(sources={self.source_names!r}, "
            f"seq_len={self._seq_len}, batch_size={self._batch_size}, "
            f"rank={self._rank}/{self._world_size}, mode={self._mode!r}, "
            f"global_step={self._global_step})"
        )
