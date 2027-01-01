"""Unit tests for Layer 2 Phase 1 matched-65k uint16 tokenizers."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase1_tokenizers import BPECodec, EIWv2Codec, SuperBPECodec, split_utf8_bytes

TRAIN_SAMPLE = (
    "The quick brown fox jumps over the lazy dog. " * 200
    + "SuperBPE learns multi-word superwords across whitespace boundaries.\n" * 180
    + "In information theory, Tunstall coding equalizes token information.\n" * 150
    + "   \t\r\n\n  Hello, world! 12345 67890.\n" * 80
).encode("utf-8")

EDGE_SAMPLES = [
    b"",
    b"a",
    b"   \t\r\n\n  ",
    b"The quick brown fox jumps over the lazy dog.",
    "Hello 世界 🚀 नमस्ते العربية\nLine 2\t\tindented".encode("utf-8"),
    "emoji storm: 👨‍👩‍👧‍👦🔥✨🎯💯 — smart quotes “hi” ‘bye’".encode("utf-8"),
    b"\x00\x01\x02\xff\xfe\xfd",
    bytes(range(256)),
    TRAIN_SAMPLE[:4096],
]


def _assert_sha256_roundtrip(codec, samples: list[bytes]) -> None:
    for raw in samples:
        toks = codec.encode(raw)
        assert toks.dtype == np.dtype("<u2")
        if len(toks) > 0:
            assert int(toks.min()) >= 0
            assert int(toks.max()) < codec.vocab_size <= 65536
        decoded = codec.decode(toks)
        assert hashlib.sha256(decoded).hexdigest() == hashlib.sha256(raw).hexdigest()


def test_split_utf8_bytes_lossless_on_arbitrary_bytes() -> None:
    for raw in EDGE_SAMPLES:
        assert b"".join(split_utf8_bytes(raw)) == raw


def test_bpe_codec_roundtrip_and_serialization(tmp_path: Path) -> None:
    codec = BPECodec.train(TRAIN_SAMPLE, vocab_size=512, min_pair_count=2)
    assert 256 < codec.vocab_size <= 512
    _assert_sha256_roundtrip(codec, EDGE_SAMPLES)

    in_dist = ("The quick brown fox jumps over the lazy dog. " * 20).encode("utf-8")
    assert len(codec.encode(in_dist)) < len(in_dist) / 3.0

    p = tmp_path / "bpe.json"
    codec.save(p)
    loaded = BPECodec.load(p)
    assert loaded.vocab_size == codec.vocab_size
    for raw in EDGE_SAMPLES:
        np.testing.assert_array_equal(loaded.encode(raw), codec.encode(raw))


def test_superbpe_codec_roundtrip_and_cross_whitespace(tmp_path: Path) -> None:
    bpe = BPECodec.train(TRAIN_SAMPLE, vocab_size=384, min_pair_count=2)
    codec = SuperBPECodec.train(
        TRAIN_SAMPLE,
        vocab_size=640,
        stage1_vocab=384,
        min_pair_count=2,
        stage1_merges=bpe.merges,
    )
    assert 384 < codec.vocab_size <= 640
    _assert_sha256_roundtrip(codec, EDGE_SAMPLES)

    # Stage 2 should produce strictly shorter or equal sequences than Stage 1 BPE on in-dist text
    in_dist = ("The quick brown fox jumps over the lazy dog. " * 20).encode("utf-8")
    assert len(codec.encode(in_dist)) < len(bpe.encode(in_dist))

    p = tmp_path / "superbpe.json"
    codec.save(p)
    loaded = SuperBPECodec.load(p)
    assert loaded.vocab_size == codec.vocab_size
    assert loaded.stage1_vocab == codec.stage1_vocab
    for raw in EDGE_SAMPLES:
        np.testing.assert_array_equal(loaded.encode(raw), codec.encode(raw))


@pytest.mark.parametrize("allow_cross_word", [False, True])
def test_eiw_v2_codec_roundtrip_and_serialization(tmp_path: Path, allow_cross_word: bool) -> None:
    codec = EIWv2Codec.train(
        TRAIN_SAMPLE,
        vocab_size=1024,
        min_child_count=2,
        max_token_bytes=20,
        allow_cross_word=allow_cross_word,
    )
    assert 256 < codec.vocab_size <= 1024
    _assert_sha256_roundtrip(codec, EDGE_SAMPLES)

    in_dist = ("The quick brown fox jumps over the lazy dog. " * 20).encode("utf-8")
    assert len(codec.encode(in_dist)) < len(in_dist) / 3.0

    p = tmp_path / f"eiw_v2_{int(allow_cross_word)}.json"
    codec.save(p)
    loaded = EIWv2Codec.load(p)
    assert loaded.vocab_size == codec.vocab_size
    assert loaded.allow_cross_word == allow_cross_word
    for raw in EDGE_SAMPLES:
        np.testing.assert_array_equal(loaded.encode(raw), codec.encode(raw))


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        BPECodec.train(b"abc", vocab_size=100)
    with pytest.raises(ValueError, match="vocab_size"):
        BPECodec.train(b"abc", vocab_size=70000)
    with pytest.raises(ValueError, match="stage1_vocab"):
        SuperBPECodec.train(b"abc", vocab_size=512, stage1_vocab=600)
    with pytest.raises(ValueError, match="vocab_size"):
        EIWv2Codec.train(b"abc", vocab_size=100)
    with pytest.raises(ValueError, match="vocab_size"):
        EIWv2Codec.train(b"abc", vocab_size=70000)
