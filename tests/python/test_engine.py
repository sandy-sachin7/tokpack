from __future__ import annotations

from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

import tokpack
from tokpack.engine import DistributedTpkLoader, TpkMixSource, feistel_permute

_RANGE_EXACT_RE = re.compile(r"^bytes=(\d+)-(\d+)$")
_RANGE_SUFFIX_RE = re.compile(r"^bytes=-(\d+)$")


def _make_doc_shard(
    path: Path,
    doc_lengths: list[int],
    *,
    vocab_size: int = 32768,
    block_tokens: int = 256,
    base_token: int = 0,
    embed_docs: bool = True,
    sequential: bool = False,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    total = sum(doc_lengths)
    if sequential:
        tokens = (np.arange(total, dtype=np.uint32) + base_token) % vocab_size
    else:
        rng = np.random.default_rng(base_token + 17)
        tokens = rng.integers(
            base_token,
            min(vocab_size, base_token + 10000),
            size=total,
            dtype=np.uint32,
        )
    tokpack.encode_array(
        tokens,
        path,
        vocab_size=vocab_size,
        block_tokens=block_tokens,
        doc_lengths=doc_lengths if embed_docs else None,
    )
    ranges: list[tuple[int, int]] = []
    pos = 0
    for dl in doc_lengths:
        ranges.append((pos, pos + dl))
        pos += dl
    return tokens, ranges


class _RangeFixtureServer:
    def __init__(self, files: dict[str, Path]) -> None:
        self.files = files
        self.request_log: list[tuple[str, str | None]] = []
        self.lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_HEAD(self) -> None:  # noqa: N802
                name = self.path.split("?", 1)[0].lstrip("/")
                with parent.lock:
                    parent.request_log.append((name, "HEAD"))
                file_path = parent.files.get(name)
                if file_path is None or not file_path.is_file():
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(file_path.stat().st_size))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("ETag", '"test-etag-v1"')
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                name = self.path.split("?", 1)[0].lstrip("/")
                range_hdr = self.headers.get("Range")
                with parent.lock:
                    parent.request_log.append((name, range_hdr))
                file_path = parent.files.get(name)
                if file_path is None or not file_path.is_file():
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                data = file_path.read_bytes()
                file_len = len(data)
                if range_hdr is None:
                    self.send_response(200)
                    self.send_header("Content-Length", str(file_len))
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("ETag", '"test-etag-v1"')
                    self.end_headers()
                    self.wfile.write(data)
                    return

                m_exact = _RANGE_EXACT_RE.match(range_hdr)
                m_suffix = _RANGE_SUFFIX_RE.match(range_hdr)
                if m_exact:
                    start = int(m_exact.group(1))
                    end = min(int(m_exact.group(2)), file_len - 1)
                elif m_suffix:
                    suffix = int(m_suffix.group(1))
                    start = max(0, file_len - suffix)
                    end = file_len - 1
                else:
                    self.send_response(416)
                    self.end_headers()
                    return

                chunk = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_len}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("ETag", '"test-etag-v1"')
                self.end_headers()
                self.wfile.write(chunk)
                with parent.lock:
                    parent.status_206_count += 1

        self.status_206_count = 0

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.port}/{name}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 16, 17, 1000])
def test_feistel_bijection(n: int) -> None:
    seen = [feistel_permute(i, n, seed=123, epoch=0, source_idx=0) for i in range(n)]
    assert sorted(seen) == list(range(n))

    if n > 1:
        other_epoch = [
            feistel_permute(i, n, seed=123, epoch=1, source_idx=0) for i in range(n)
        ]
        assert sorted(other_epoch) == list(range(n))
        if n >= 7:
            assert other_epoch != seen


def test_validation_errors(tmp_path: Path) -> None:
    shard_path = tmp_path / "s.tpk"
    _make_doc_shard(shard_path, [64, 64], embed_docs=False)
    src = TpkMixSource(name="a", urls=[str(shard_path)])

    with pytest.raises(ValueError, match="seq_len"):
        DistributedTpkLoader([src], seq_len=0, batch_size=1)
    with pytest.raises(ValueError, match="batch_size"):
        DistributedTpkLoader([src], seq_len=16, batch_size=0)
    with pytest.raises(ValueError, match="rank"):
        DistributedTpkLoader([src], seq_len=16, batch_size=1, rank=2, world_size=2)
    with pytest.raises(ValueError, match="sources"):
        DistributedTpkLoader([], seq_len=16, batch_size=1)
    with pytest.raises(ValueError, match="weight"):
        DistributedTpkLoader(
            [TpkMixSource(name="a", urls=[str(shard_path)], weight=0.0)],
            seq_len=16,
            batch_size=1,
        )
    with pytest.raises(ValueError, match="urls"):
        DistributedTpkLoader(
            [TpkMixSource(name="a", urls=[])],
            seq_len=16,
            batch_size=1,
        )
    with pytest.raises(ValueError, match="mode"):
        DistributedTpkLoader([src], seq_len=16, batch_size=1, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="DOC1"):
        DistributedTpkLoader([src], seq_len=16, batch_size=1, mode="packed")


def test_multi_rank_fsl_disjoint_coverage(tmp_path: Path) -> None:
    seq_len = 16
    batch_size = 2
    world_size = 4
    num_windows = 32  # exact multiple of world_size * batch_size (8)
    total_tokens = num_windows * seq_len

    shard_path = tmp_path / "unique.tpk"
    _make_doc_shard(
        shard_path,
        [total_tokens],
        vocab_size=65536,
        block_tokens=128,
        base_token=0,
        embed_docs=False,
        sequential=True,
    )
    src = TpkMixSource(name="main", urls=[str(shard_path)])

    seen_starts: list[int] = []
    steps_per_epoch = num_windows // (world_size * batch_size)
    for rank in range(world_size):
        with DistributedTpkLoader(
            [src],
            seq_len=seq_len,
            batch_size=batch_size,
            rank=rank,
            world_size=world_size,
            seed=99,
            mode="fsl",
        ) as loader:
            for _ in range(steps_per_epoch):
                batch = next(loader)
                assert batch["input_ids"].shape == (batch_size, seq_len)
                assert batch["source_ids"].shape == (batch_size,)
                assert batch["source_ids"].dtype == torch.int32
                assert batch["source_ids"].tolist() == [0] * batch_size
                for row in batch["input_ids"]:
                    seen_starts.append(int(row[0].item()))

    expected_starts = [w * seq_len for w in range(num_windows)]
    assert len(seen_starts) == num_windows
    assert len(set(seen_starts)) == num_windows
    assert sorted(seen_starts) == expected_starts


@pytest.mark.parametrize("mode", ["fsl", "packed"])
def test_checkpoint_resume_bit_exact(tmp_path: Path, mode: str) -> None:
    s1 = tmp_path / "src1.tpk"
    s2 = tmp_path / "src2.tpk"
    _make_doc_shard(
        s1,
        [15, 64, 19, 110, 42, 33, 88, 24, 51, 77, 130, 12],
        block_tokens=128,
        base_token=100,
    )
    _make_doc_shard(
        s2,
        [45, 92, 18, 210, 31, 67, 48, 83, 29, 60],
        block_tokens=128,
        base_token=2000,
    )
    sources = [
        TpkMixSource(name="web", urls=[str(s1)], weight=0.6),
        TpkMixSource(name="code", urls=[str(s2)], weight=0.4),
    ]

    with DistributedTpkLoader(
        sources,
        seq_len=64,
        batch_size=2,
        rank=1,
        world_size=2,
        seed=2026,
        mode=mode,  # type: ignore[arg-type]
    ) as full_loader:
        uninterrupted = [next(full_loader) for _ in range(50)]

    with DistributedTpkLoader(
        sources,
        seq_len=64,
        batch_size=2,
        rank=1,
        world_size=2,
        seed=2026,
        mode=mode,  # type: ignore[arg-type]
    ) as first_half:
        for _ in range(25):
            next(first_half)
        state = first_half.state_dict()
        payload = json.dumps(state)
        assert len(payload) < 1024
        restored_state = json.loads(payload)

    with DistributedTpkLoader(
        sources,
        seq_len=64,
        batch_size=2,
        rank=1,
        world_size=2,
        seed=2026,
        mode=mode,  # type: ignore[arg-type]
    ) as resumed:
        resumed.load_state_dict(restored_state)
        second_half = [next(resumed) for _ in range(25)]

    for step_idx, (expected, actual) in enumerate(
        zip(uninterrupted[25:], second_half), start=25
    ):
        assert torch.equal(expected["input_ids"], actual["input_ids"]), (
            f"mode={mode} step={step_idx} input_ids mismatch"
        )
        assert torch.equal(expected["source_ids"], actual["source_ids"]), (
            f"step={step_idx} source_ids mismatch"
        )
        if mode == "packed":
            assert torch.equal(expected["doc_ids"], actual["doc_ids"]), (
                f"step={step_idx} doc_ids mismatch"
            )
            assert len(expected["cu_seqlens"]) == len(actual["cu_seqlens"])
            for b, (ce, ca) in enumerate(
                zip(expected["cu_seqlens"], actual["cu_seqlens"])
            ):
                assert torch.equal(ce, ca), (
                    f"step={step_idx} batch={b} cu_seqlens mismatch"
                )


def test_multi_source_mixing_weights(tmp_path: Path) -> None:
    paths = []
    for i in range(3):
        p = tmp_path / f"mix_{i}.tpk"
        _make_doc_shard(p, [1024], block_tokens=256, base_token=i * 1000)
        paths.append(p)

    sources = [
        TpkMixSource(name="web", urls=[str(paths[0])], weight=60.0),
        TpkMixSource(name="code", urls=[str(paths[1])], weight=25.0),
        TpkMixSource(name="math", urls=[str(paths[2])], weight=15.0),
    ]
    with DistributedTpkLoader(
        sources,
        seq_len=32,
        batch_size=1,
        seed=7,
        mode="fsl",
    ) as loader:
        counts = Counter(loader.source_for_step(step) for step in range(500))

    assert counts[0] == 300
    assert counts[1] == 125
    assert counts[2] == 75


def test_packed_doc_boundaries_and_long_docs(tmp_path: Path) -> None:
    # Encode unique sequential tokens with mixed lengths including > seq_len (200 > 64)
    doc_lengths = [10, 200, 15, 30, 80, 12]
    shard_path = tmp_path / "docs.tpk"
    tokens, doc_ranges = _make_doc_shard(
        shard_path,
        doc_lengths,
        vocab_size=65536,
        block_tokens=128,
        base_token=10,
        embed_docs=True,
        sequential=True,
    )
    tok_to_doc: dict[int, int] = {}
    for doc_id, (s, e) in enumerate(doc_ranges):
        for t in tokens[s:e]:
            tok_to_doc[int(t)] = doc_id

    src = TpkMixSource(name="docs", urls=[str(shard_path)])
    seq_len = 64
    with DistributedTpkLoader(
        [src],
        seq_len=seq_len,
        batch_size=2,
        seed=42,
        mode="packed",
    ) as loader:
        for _ in range(8):
            batch = next(loader)
            input_ids = batch["input_ids"]
            doc_ids = batch["doc_ids"]
            cu_seqlens = batch["cu_seqlens"]
            assert input_ids.shape == (2, seq_len)
            assert doc_ids.shape == (2, seq_len)
            assert doc_ids.dtype == torch.int32
            assert batch["source_ids"].shape == (2,)
            assert batch["source_ids"].dtype == torch.int32
            assert batch["source_ids"].tolist() == [0, 0]
            assert len(cu_seqlens) == 2

            for b in range(2):
                cu = cu_seqlens[b]
                assert cu.dtype == torch.int32
                cu_list = cu.tolist()
                assert cu_list[0] == 0
                assert cu_list[-1] == seq_len
                assert all(cu_list[i] < cu_list[i + 1] for i in range(len(cu_list) - 1))

                for seg_idx in range(len(cu_list) - 1):
                    s_pos, e_pos = cu_list[seg_idx], cu_list[seg_idx + 1]
                    seg_tokens = input_ids[b, s_pos:e_pos].tolist()
                    seg_doc_ids = doc_ids[b, s_pos:e_pos].tolist()
                    assert all(d == seg_idx for d in seg_doc_ids)
                    # Verify zero cross-document bleed and contiguous token IDs
                    orig_docs = {tok_to_doc[t] for t in seg_tokens}
                    assert len(orig_docs) == 1
                    assert seg_tokens == list(
                        range(seg_tokens[0], seg_tokens[0] + len(seg_tokens))
                    )


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("mode", ["fsl", "packed"])
def test_remote_http_matches_local_and_prefetches(
    tmp_path: Path, backend: str, mode: str
) -> None:
    shard_path = tmp_path / "remote.tpk"
    _make_doc_shard(
        shard_path,
        [100, 150, 200, 120, 80, 90, 110, 174],
        block_tokens=128,
        base_token=500,
    )
    server = _RangeFixtureServer({"remote.tpk": shard_path})
    try:
        local_src = TpkMixSource(name="s", urls=[str(shard_path)])
        remote_src = TpkMixSource(name="s", urls=[server.url("remote.tpk")])

        with DistributedTpkLoader(
            [local_src],
            seq_len=32,
            batch_size=2,
            seed=11,
            mode=mode,  # type: ignore[arg-type]
            prefetch_batches=2,
        ) as local_loader, DistributedTpkLoader(
            [remote_src],
            seq_len=32,
            batch_size=2,
            seed=11,
            mode=mode,  # type: ignore[arg-type]
            prefetch_batches=2,
            backend=backend,  # type: ignore[arg-type]
        ) as remote_loader:
            remote_shard = remote_loader._sources[0].shards[0]
            with patch.object(
                remote_shard, "prefetch_ranges", wraps=remote_shard.prefetch_ranges
            ) as prefetch_spy:
                for step in range(6):
                    lb = next(local_loader)
                    rb = next(remote_loader)
                    assert torch.equal(lb["input_ids"], rb["input_ids"]), (
                        f"mode={mode} backend={backend} step={step} mismatch"
                    )
                    assert torch.equal(lb["source_ids"], rb["source_ids"])
                    if mode == "packed":
                        assert torch.equal(lb["doc_ids"], rb["doc_ids"])
                        assert len(lb["cu_seqlens"]) == len(rb["cu_seqlens"])
                        for ce, ca in zip(lb["cu_seqlens"], rb["cu_seqlens"]):
                            assert torch.equal(ce, ca)
                assert prefetch_spy.call_count == 6
        assert server.status_206_count > 0
    finally:
        server.close()


def test_packed_prefetch_ahead_short_docs(tmp_path: Path) -> None:
    shard_path = tmp_path / "short_docs.tpk"
    # 40 short docs of length 8; with seq_len=64 and batch_size=2, each batch needs 16 docs.
    _make_doc_shard(
        shard_path,
        [8] * 40,
        block_tokens=64,
        base_token=10,
    )
    server = _RangeFixtureServer({"short_docs.tpk": shard_path})
    try:
        src = TpkMixSource(name="short", urls=[server.url("short_docs.tpk")])
        with DistributedTpkLoader(
            [src],
            seq_len=64,
            batch_size=2,
            seed=7,
            mode="packed",
            prefetch_batches=1,
            backend="rust",
        ) as loader:
            remote_shard = loader._sources[0].shards[0]
            with patch.object(
                remote_shard, "prefetch_ranges", wraps=remote_shard.prefetch_ranges
            ) as prefetch_spy:
                next(loader)
                assert prefetch_spy.call_count == 1
                (ranges,), kwargs = prefetch_spy.call_args
                assert kwargs.get("wait") is False
                assert len(ranges) == 16
                assert all(end - start == 8 for start, end in ranges)
    finally:
        server.close()


def test_checkpoint_config_hash_rejects_mismatches(tmp_path: Path) -> None:
    s1 = tmp_path / "s1.tpk"
    s2 = tmp_path / "s2.tpk"
    _make_doc_shard(s1, [32] * 16, block_tokens=128, base_token=10)
    _make_doc_shard(s2, [48] * 16, block_tokens=128, base_token=10)

    src1 = [TpkMixSource(name="main", urls=[str(s1)], weight=1.0)]
    with DistributedTpkLoader(
        src1,
        seq_len=32,
        batch_size=2,
        seed=42,
        mode="packed",
        eos_token_id=None,
    ) as base:
        next(base)
        state = base.state_dict()
        assert isinstance(state.get("config_hash"), str)
        assert len(state["config_hash"]) == 16
        assert len(json.dumps(state)) < 1024

    mismatches: list[tuple[str, list[TpkMixSource], dict[str, Any]]] = [
        ("seq_len", src1, {"seq_len": 64, "batch_size": 2, "mode": "packed", "eos_token_id": None}),
        ("batch_size", src1, {"seq_len": 32, "batch_size": 4, "mode": "packed", "eos_token_id": None}),
        ("mode", src1, {"seq_len": 32, "batch_size": 2, "mode": "fsl", "eos_token_id": None}),
        ("eos_token_id", src1, {"seq_len": 32, "batch_size": 2, "mode": "packed", "eos_token_id": 0}),
        (
            "weight",
            [TpkMixSource(name="main", urls=[str(s1)], weight=2.0)],
            {"seq_len": 32, "batch_size": 2, "mode": "packed", "eos_token_id": None},
        ),
        (
            "shard_len",
            [TpkMixSource(name="main", urls=[str(s2)], weight=1.0)],
            {"seq_len": 32, "batch_size": 2, "mode": "packed", "eos_token_id": None},
        ),
    ]
    for label, srcs, kwargs in mismatches:
        with DistributedTpkLoader(srcs, seed=42, **kwargs) as other:
            with pytest.raises(ValueError, match="config_hash"):
                other.load_state_dict(state)


def test_checkpoint_config_hash_rejects_same_counts_different_content_and_boundaries(
    tmp_path: Path,
) -> None:
    # (a) Identical tokens (same sha256) and same (total_tokens=80, doc_count=2),
    #     but different document boundaries: [32, 48] vs [48, 32].
    tokens_a = np.arange(1, 81, dtype=np.uint32)
    s_bounds_1 = tmp_path / "bounds_32_48.tpk"
    s_bounds_2 = tmp_path / "bounds_48_32.tpk"
    tokpack.encode_array(tokens_a, s_bounds_1, 256, doc_lengths=[32, 48])
    tokpack.encode_array(tokens_a, s_bounds_2, 256, doc_lengths=[48, 32])

    # (b) Different tokens (different sha256) with identical counts & boundaries [32, 48].
    tokens_b = np.arange(101, 181, dtype=np.uint32)
    s_diff_tok = tmp_path / "diff_tokens_32_48.tpk"
    tokpack.encode_array(tokens_b, s_diff_tok, 256, doc_lengths=[32, 48])

    with DistributedTpkLoader(
        [TpkMixSource(name="main", urls=[str(s_bounds_1)])],
        seq_len=16,
        batch_size=2,
        seed=7,
        mode="packed",
    ) as loader:
        next(loader)
        state = loader.state_dict()

    for other_path in (s_bounds_2, s_diff_tok):
        with DistributedTpkLoader(
            [TpkMixSource(name="main", urls=[str(other_path)])],
            seq_len=16,
            batch_size=2,
            seed=7,
            mode="packed",
        ) as other:
            with pytest.raises(ValueError, match="config_hash"):
                other.load_state_dict(state)


def test_packed_prefetch_ahead_with_eos_and_multi_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    # 60 short docs of length 7 (none end with eos_token_id=999 -> effective length 8).
    doc_lengths = [7] * 60
    tokens = np.arange(1, sum(doc_lengths) + 1, dtype=np.uint32)
    shard_path = tmp_path / "short_docs_eos.tpk"
    tokpack.encode_array(tokens, shard_path, 1024, doc_lengths=doc_lengths)

    server = _RangeFixtureServer({shard_path.name: shard_path})
    try:
        url = server.url(shard_path.name)
        src = [TpkMixSource(name="docs", urls=[url])]
        with DistributedTpkLoader(
            src,
            seq_len=32,
            batch_size=2,
            seed=11,
            mode="packed",
            prefetch_batches=2,
            cache_blocks=64,
            backend="rust",
            eos_token_id=999,
        ) as loader:
            remote_shard = loader._sources[0].shards[0]
            prefetched: list[tuple[int, int]] = []
            orig_prefetch = remote_shard.prefetch_ranges

            def spy_prefetch(ranges, *, wait: bool = True):
                prefetched.extend(ranges)
                return orig_prefetch(ranges, wait=wait)

            remote_shard.prefetch_ranges = spy_prefetch  # type: ignore[method-assign]

            # Step 0 triggers prefetch for steps 1 and 2.
            next(loader)
            predicted_set = set(prefetched)

            # Record the exact doc ranges actually read during steps 1 and 2.
            read_ranges: set[tuple[int, int]] = set()
            orig_read_doc = remote_shard.read_doc

            def spy_read_doc(local_doc_idx: int):
                read_ranges.add(remote_shard.doc_range(local_doc_idx))
                return orig_read_doc(local_doc_idx)

            remote_shard.read_doc = spy_read_doc  # type: ignore[method-assign]
            next(loader)
            next(loader)

            # Every doc read across steps 1 and 2 must have been prefetched at step 0.
            assert read_ranges.issubset(predicted_set), (
                f"missed {len(read_ranges - predicted_set)} docs across 2 prefetched steps"
            )
            # With eff_len=8, 2 steps * 2 * 32 = 128 tokens = 16 unique docs.
            assert len(read_ranges) >= 16
    finally:
        server.close()
