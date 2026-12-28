"""Tests for CodecId=3 (MultimodalRvqRans): 2D Audio RVQ, 3D Video VQ, frame seeking, remote HTTP Range, DOC1, and tamper rejection."""

from __future__ import annotations

import functools
import http.server
import os
import threading
from pathlib import Path

import numpy as np
import pytest

import tokpack
from tokpack import RemoteTpkShard, TpkShard, encode_multimodal


class _RangeRequestHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return
        file_size = os.path.getsize(path)
        range_hdr = self.headers.get("Range")
        if not range_hdr or not range_hdr.startswith("bytes="):
            self.send_response(200)
            self.send_header("Content-Length", str(file_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            with open(path, "rb") as f:
                self.wfile.write(f.read())
            return

        spec = range_hdr[len("bytes=") :].strip()
        start_s, end_s = spec.split("-", 1)
        if start_s == "":
            suffix = int(end_s)
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1
            end = min(end, file_size - 1)
        length = end - start + 1
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            self.wfile.write(f.read(length))


def _start_http_server(directory: Path):
    handler = functools.partial(_RangeRequestHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def _make_audio_rvq(num_frames: int, q: int, vocab: int, dtype: np.dtype) -> np.ndarray:
    rng = np.random.default_rng(42)
    arr = np.empty((num_frames, q), dtype=dtype)
    probs = 1.0 / (np.arange(1, vocab + 1) ** 1.15)
    probs /= probs.sum()
    arr[0] = rng.integers(0, vocab, size=q, dtype=dtype)
    for t in range(1, num_frames):
        for c in range(q):
            if c == 0 and rng.random() < 0.65:
                arr[t, c] = arr[t - 1, c]
            elif c == 1 and rng.random() < 0.40:
                arr[t, c] = arr[t - 1, c]
            elif c < 2:
                arr[t, c] = rng.choice(vocab, p=probs)
            else:
                arr[t, c] = rng.integers(0, vocab, dtype=dtype)
    return arr


def _make_video_vq(num_frames: int, h: int, w: int, vocab: int) -> np.ndarray:
    rng = np.random.default_rng(99)
    arr = np.empty((num_frames, h, w), dtype=np.uint32)
    probs = 1.0 / (np.arange(1, vocab + 1) ** 1.2)
    probs /= probs.sum()
    arr[0] = rng.choice(vocab, size=(h, w), p=probs).astype(np.uint32)
    for t in range(1, num_frames):
        keep = rng.random((h, w)) < 0.80
        fresh = rng.choice(vocab, size=(h, w), p=probs).astype(np.uint32)
        arr[t] = np.where(keep, arr[t - 1], fresh)
    return arr


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32])
def test_audio_rvq_roundtrip_and_frame_seek(tmp_path: Path, dtype: np.dtype) -> None:
    arr = _make_audio_rvq(530, 8, 2048, dtype)
    dst = tmp_path / f"audio_{np.dtype(dtype).name}.tpk"
    meta = encode_multimodal(arr, dst, vocab_size=2048, block_frames=128)
    assert meta["codec"] == "multimodal_rvq"

    shard = TpkShard(dst)
    assert shard.codec == "multimodal_rvq"
    assert shard.tensor_shape == (530, 8)
    assert shard.verify() is True

    # Full decode
    assert np.array_equal(shard.read_all().reshape(arr.shape), arr)

    # Aligned frame slice
    assert np.array_equal(shard.read_frames(0, 128), arr[0:128])
    # Cross-block frame slice
    assert np.array_equal(shard.read_frames(100, 160), arr[100:260])
    # Tail frame slice (partial last block)
    assert np.array_equal(shard.read_frames(500, 30), arr[500:530])
    # Empty frame slice
    empty = shard.read_frames(10, 0)
    assert empty.shape == (0, 8)
    assert empty.dtype == arr.dtype

    # Out-of-bounds
    with pytest.raises(IndexError):
        shard.read_frames(520, 20)


def test_video_vq_roundtrip_and_frame_seek(tmp_path: Path) -> None:
    arr = _make_video_vq(70, 16, 16, 16384)
    dst = tmp_path / "video.tpk"
    meta = encode_multimodal(arr, dst, vocab_size=16384, block_frames=16)
    assert meta["codec"] == "multimodal_rvq"

    shard = TpkShard(dst)
    assert shard.tensor_shape == (70, 16, 16)
    assert shard.verify() is True
    assert np.array_equal(shard.read_all().reshape(arr.shape), arr)

    # Cross-block + tail
    assert np.array_equal(shard.read_frames(12, 25), arr[12:37])
    assert np.array_equal(shard.read_frames(64, 6), arr[64:70])


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_remote_http_range_read_frames(tmp_path: Path, backend: str) -> None:
    arr = _make_video_vq(48, 8, 8, 4096)
    dst = tmp_path / "remote_video.tpk"
    encode_multimodal(arr, dst, vocab_size=4096, block_frames=16)

    server, base_url = _start_http_server(tmp_path)
    try:
        rshard = RemoteTpkShard(f"{base_url}/{dst.name}", backend=backend)
        try:
            assert rshard.codec == "multimodal_rvq"
            assert rshard.tensor_shape == (48, 8, 8)
            assert np.array_equal(rshard.read_frames(0, 16), arr[0:16])
            assert np.array_equal(rshard.read_frames(10, 22), arr[10:32])
            assert np.array_equal(rshard.read_frames(40, 8), arr[40:48])
        finally:
            rshard.close()
    finally:
        server.shutdown()
        server.server_close()


def test_multimodal_with_doc1(tmp_path: Path) -> None:
    arr = _make_audio_rvq(256, 8, 2048, np.uint16)
    # Two documents of 128 frames each (128 * 8 = 1024 tokens each)
    doc_lengths = [1024, 1024]
    dst = tmp_path / "audio_docs.tpk"
    encode_multimodal(arr, dst, vocab_size=2048, block_frames=64, doc_lengths=doc_lengths)

    shard = TpkShard(dst)
    assert shard.verify() is True
    assert shard.tensor_shape == (256, 8)
    assert shard.doc_count == 2
    assert shard.doc_range(0) == (0, 1024)
    assert shard.doc_range(1) == (1024, 2048)
    assert np.array_equal(shard.read_doc(0).reshape(128, 8), arr[:128])
    assert np.array_equal(shard.read_doc(1).reshape(128, 8), arr[128:])


def test_multimodal_tamper_rejection(tmp_path: Path) -> None:
    arr = _make_audio_rvq(128, 8, 2048, np.uint16)
    dst = tmp_path / "tamper.tpk"
    encode_multimodal(arr, dst, vocab_size=2048, block_frames=64)
    raw = bytearray(dst.read_bytes())

    # 1. Tamper inside model byte (triggers metadata CRC32 mismatch on open)
    bad_model = bytearray(raw)
    bad_model[70] ^= 0x01
    bad_model_path = tmp_path / "bad_model.tpk"
    bad_model_path.write_bytes(bad_model)
    with pytest.raises(ValueError):
        TpkShard(bad_model_path)

    # 2. Tamper inside compressed block payload (triggers block CRC32 / checksum failure)
    import struct

    footer_offset = struct.unpack_from("<Q", raw, len(raw) - 8)[0]
    bad_block = bytearray(raw)
    bad_block[footer_offset - 1] ^= 0x01
    bad_block_path = tmp_path / "bad_block.tpk"
    bad_block_path.write_bytes(bad_block)
    shard = TpkShard(bad_block_path)
    assert shard.verify() is False


def test_multimodal_non_multimodal_rejects_read_frames(tmp_path: Path) -> None:
    arr = np.arange(128, dtype=np.uint16)
    dst = tmp_path / "text1d.tpk"
    tokpack.encode_array(arr, dst, vocab_size=256, block_tokens=64)
    shard = TpkShard(dst)
    assert shard.tensor_shape is None
    with pytest.raises(ValueError):
        shard.read_frames(0, 1)
