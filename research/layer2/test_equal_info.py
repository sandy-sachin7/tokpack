"""Unit tests for Layer 2 Static 16-bit Equal-Info Windows codec."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equal_info import EqualInfoCodec


def test_equal_info_roundtrip_edge_cases_and_serialization(tmp_path: Path) -> None:
    train = (
        "The quick brown fox jumps over the lazy dog. " * 200
        + "In information theory, Tunstall coding maps variable-length strings to fixed-width codes.\n"
        * 150
    ).encode("utf-8")

    codec = EqualInfoCodec.train(train, vocab_size=1024, min_child_count=2, max_token_bytes=12)
    assert 256 < codec.vocab_size <= 1024

    # Must roundtrip arbitrary UTF-8, emojis, CJK, NUL bytes, all 256 byte values, and empty bytes
    samples = [
        b"",
        b"a",
        b"The quick brown fox jumps over the lazy dog.",
        "Hello 世界 🚀 नमस्ते العربية\x00\xff\xfe".encode("utf-8"),
        bytes(range(256)),
        train[:4096],
    ]
    for raw in samples:
        toks = codec.encode(raw)
        assert toks.dtype == np.dtype("<u2")
        assert codec.decode(toks) == raw

    # Compression check on in-distribution text
    in_dist = ("The quick brown fox jumps over the lazy dog. " * 20).encode("utf-8")
    assert len(codec.encode(in_dist)) < len(in_dist) / 3.0

    # Save / load roundtrip
    vocab_path = tmp_path / "eiw_vocab.json"
    codec.save(vocab_path)
    loaded = EqualInfoCodec.load(vocab_path)
    assert loaded.vocab_size == codec.vocab_size
    for raw in samples:
        np.testing.assert_array_equal(loaded.encode(raw), codec.encode(raw))
        assert loaded.decode(loaded.encode(raw)) == raw


def test_equal_info_validation() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        EqualInfoCodec.train(b"abc", vocab_size=100)
    with pytest.raises(ValueError, match="vocab_size"):
        EqualInfoCodec.train(b"abc", vocab_size=70000)
