import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import tokpack
from tokpack.dataset import TpkDataset


def _sample_u16(n: int, vocab_size: int = 50257, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Zipf-like skewed tokens clamped to vocab_size
    raw = rng.zipf(1.4, size=n) - 1
    return np.clip(raw, 0, vocab_size - 1).astype(np.uint16)


def _sample_u32(n: int, vocab_size: int = 131072, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, vocab_size, size=n, dtype=np.uint32)
    # Guarantee several values > 65535
    arr[:16] = np.arange(70000, 70016, dtype=np.uint32)
    return arr


def test_encode_and_random_read_u16(tmp_path: Path) -> None:
    arr = _sample_u16(10_000, vocab_size=50257)
    tpk_path = tmp_path / "u16.tpk"

    meta = tokpack.encode_array(arr, str(tpk_path), vocab_size=50257, block_tokens=4096)
    assert meta["total_tokens"] == 10_000
    assert meta["num_blocks"] == 3
    assert meta["dtype"] == "uint16"

    shard = tokpack.TpkShard(str(tpk_path))
    assert shard.total_tokens == 10_000
    assert shard.num_blocks == 3
    assert shard.block_tokens == 4096
    assert shard.dtype == "uint16"
    assert shard.codec == "bigram_lz"
    assert shard.vocab_size == 50257
    assert shard.prob_bits == 13
    assert len(shard.sha256) == 64
    assert shard.verify() is True

    np.testing.assert_array_equal(shard.read_block(0), arr[:4096])
    np.testing.assert_array_equal(shard.read_block(1), arr[4096:8192])
    np.testing.assert_array_equal(shard.read_block(2), arr[8192:])

    # Cross-block reads
    np.testing.assert_array_equal(shard.read_range(4000, 300), arr[4000:4300])
    np.testing.assert_array_equal(shard.read_range(8000, 2000), arr[8000:10_000])
    np.testing.assert_array_equal(shard.read_range(0, 0), arr[0:0])


def test_encode_and_read_u32(tmp_path: Path) -> None:
    arr = _sample_u32(10_000, vocab_size=131072)
    tpk_path = tmp_path / "u32.tpk"

    meta = tokpack.encode_array(arr, str(tpk_path), vocab_size=131072, block_tokens=4096)
    assert meta["dtype"] == "uint32"

    shard = tokpack.TpkShard(str(tpk_path))
    assert shard.dtype == "uint32"
    assert shard.vocab_size == 131072
    assert shard.verify() is True

    np.testing.assert_array_equal(shard.read_block(0), arr[:4096])
    np.testing.assert_array_equal(shard.read_range(3900, 500), arr[3900:4400])
    np.testing.assert_array_equal(shard.read_all(), arr)


def test_read_all(tmp_path: Path) -> None:
    arr16 = _sample_u16(9_000, vocab_size=32000, seed=7)
    tpk16 = tmp_path / "all16.tpk"
    tokpack.encode_array(arr16, str(tpk16), vocab_size=32000, block_tokens=2048)
    shard16 = tokpack.TpkShard(str(tpk16))
    got16 = shard16.read_all()
    assert got16.dtype == np.uint16
    assert got16.flags.writeable
    np.testing.assert_array_equal(got16, arr16)

    empty = np.empty(0, dtype=np.uint16)
    tpk_empty = tmp_path / "empty.tpk"
    tokpack.encode_array(empty, str(tpk_empty), vocab_size=32000, block_tokens=2048)
    shard_empty = tokpack.TpkShard(str(tpk_empty))
    assert shard_empty.total_tokens == 0
    assert shard_empty.verify() is True
    assert len(shard_empty.read_all()) == 0


def test_out_of_bounds_raises_index_error(tmp_path: Path) -> None:
    arr = _sample_u16(5_000, vocab_size=1024)
    tpk_path = tmp_path / "oob.tpk"
    tokpack.encode_array(arr, str(tpk_path), vocab_size=1024, block_tokens=4096)
    shard = tokpack.TpkShard(str(tpk_path))

    with pytest.raises(IndexError):
        shard.read_block(shard.num_blocks)
    with pytest.raises(IndexError):
        shard.read_block(-1)
    with pytest.raises(IndexError):
        shard.read_range(shard.total_tokens, 1)
    with pytest.raises(IndexError):
        shard.read_range(shard.total_tokens - 5, 6)
    with pytest.raises(IndexError):
        shard.read_range(-1, 4)
    with pytest.raises(IndexError):
        shard.read_range(0, -1)


def test_corrupted_file_verify_returns_false(tmp_path: Path) -> None:
    arr = _sample_u16(10_000, vocab_size=4096)
    tpk_path = tmp_path / "good.tpk"
    tokpack.encode_array(arr, str(tpk_path), vocab_size=4096, block_tokens=4096)

    raw = bytearray(tpk_path.read_bytes())
    footer_offset = int.from_bytes(raw[-8:], "little")
    # Flip a byte inside the compressed block payload just before the index
    raw[footer_offset - 10] ^= 0xFF
    corrupt_path = tmp_path / "corrupt.tpk"
    corrupt_path.write_bytes(raw)

    shard = tokpack.TpkShard(str(corrupt_path))
    assert shard.verify() is False


def test_pytorch_dataset_and_dataloader(tmp_path: Path) -> None:
    arr1 = _sample_u16(1024, vocab_size=4096, seed=1)  # 8 samples of 128
    arr2 = _sample_u16(512, vocab_size=4096, seed=2)   # 4 samples of 128
    p1 = tmp_path / "shard1.tpk"
    p2 = tmp_path / "shard2.tpk"
    tokpack.encode_array(arr1, str(p1), vocab_size=4096, block_tokens=256)
    tokpack.encode_array(arr2, str(p2), vocab_size=4096, block_tokens=256)

    ds = TpkDataset([str(p1), str(p2)], seq_len=128)
    assert len(ds) == 12

    loader = DataLoader(ds, batch_size=4, shuffle=True)
    batches = list(loader)
    assert len(batches) == 3
    collected = []
    for batch in batches:
        assert batch.shape == (4, 128)
        assert batch.dtype == torch.int64
        collected.append(batch.numpy())

    got_rows = {tuple(row.tolist()) for b in collected for row in b}
    expected_rows = {
        tuple(arr1[i : i + 128].astype(np.int64).tolist()) for i in range(0, 1024, 128)
    } | {
        tuple(arr2[i : i + 128].astype(np.int64).tolist()) for i in range(0, 512, 128)
    }
    assert got_rows == expected_rows

    # Also verify multi-worker DataLoader (pickling + lazy open via spawn)
    mp_loader = DataLoader(
        ds,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        multiprocessing_context="spawn",
    )
    mp_batches = list(mp_loader)
    assert len(mp_batches) == 3
    stacked = torch.cat(mp_batches, dim=0).numpy()
    expected = np.concatenate([arr1, arr2]).astype(np.int64).reshape(12, 128)
    np.testing.assert_array_equal(stacked, expected)


def test_cli_encode_verify_decode(tmp_path: Path) -> None:
    arr = _sample_u16(8_500, vocab_size=50257, seed=11)
    src_bin = tmp_path / "tokens.bin"
    tpk_path = tmp_path / "tokens.tpk"
    out_bin = tmp_path / "decoded.bin"
    src_bin.write_bytes(arr.astype("<u2").tobytes())

    enc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tokpack.cli",
            "encode",
            str(src_bin),
            str(tpk_path),
            "--dtype",
            "uint16",
            "--vocab-size",
            "50257",
            "--block-tokens",
            "4096",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert enc.returncode == 0, enc.stderr

    insp = subprocess.run(
        [sys.executable, "-m", "tokpack.cli", "inspect", str(tpk_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert insp.returncode == 0, insp.stderr
    assert "8500" in insp.stdout
    assert "uint16" in insp.stdout

    ver = subprocess.run(
        [sys.executable, "-m", "tokpack.cli", "verify", str(tpk_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver.returncode == 0, ver.stderr

    dec = subprocess.run(
        [sys.executable, "-m", "tokpack.cli", "decode", str(tpk_path), str(out_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dec.returncode == 0, dec.stderr
    assert out_bin.read_bytes() == src_bin.read_bytes()

    # Corrupt file fails verify with non-zero exit code
    raw = bytearray(tpk_path.read_bytes())
    footer_offset = int.from_bytes(raw[-8:], "little")
    raw[footer_offset - 10] ^= 0xFF
    corrupt_tpk = tmp_path / "corrupt.tpk"
    corrupt_tpk.write_bytes(raw)
    ver_bad = subprocess.run(
        [sys.executable, "-m", "tokpack.cli", "verify", str(corrupt_tpk)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_bad.returncode != 0


def test_encode_bin_and_validation(tmp_path: Path) -> None:
    arr = _sample_u16(2000, vocab_size=2048)
    src_bin = tmp_path / "raw.bin"
    src_bin.write_bytes(arr.astype("<u2").tobytes())
    tpk_path = tmp_path / "from_bin.tpk"

    meta = tokpack.encode_bin(str(src_bin), str(tpk_path), "uint16", vocab_size=2048, block_tokens=1024)
    assert meta["total_tokens"] == 2000
    assert meta["num_blocks"] == 2

    shard = tokpack.TpkShard(str(tpk_path))
    np.testing.assert_array_equal(shard.read_all(), arr)

    with pytest.raises(ValueError):
        tokpack.encode_array(np.zeros((2, 4), dtype=np.uint16), str(tmp_path / "bad2d.tpk"), vocab_size=16)

    with pytest.raises(ValueError):
        tokpack.encode_array(np.zeros(8, dtype=np.int64), str(tmp_path / "bad_dtype.tpk"), vocab_size=16)


def test_unaligned_bin_and_param_overflow_raise_value_error(tmp_path: Path) -> None:
    bin5 = tmp_path / "odd5.bin"
    bin5.write_bytes(b"\x01\x02\x03\x04\x05")
    with pytest.raises(ValueError) as exc5:
        tokpack.encode_bin(str(bin5), str(tmp_path / "odd5.tpk"), "uint16", vocab_size=65536)
    assert "corrupt header" not in str(exc5.value).lower()

    bin6 = tmp_path / "odd6.bin"
    bin6.write_bytes(b"\x01\x02\x03\x04\x05\x06")
    with pytest.raises(ValueError) as exc6:
        tokpack.encode_bin(str(bin6), str(tmp_path / "odd6.tpk"), "uint32", vocab_size=131072)
    assert "corrupt header" not in str(exc6.value).lower()

    arr = np.arange(16, dtype=np.uint16)
    for bad_val in (-1, 1 << 32, True):
        with pytest.raises(ValueError):
            tokpack.encode_array(arr, str(tmp_path / "bad_v.tpk"), vocab_size=bad_val)
        with pytest.raises(ValueError):
            tokpack.encode_bin(str(bin5), str(tmp_path / "bad_bv.tpk"), "uint16", vocab_size=bad_val)
    for bad_bt in (0, -1, 1 << 32, False):
        with pytest.raises(ValueError):
            tokpack.encode_array(arr, str(tmp_path / "bad_bt.tpk"), vocab_size=32, block_tokens=bad_bt)
        with pytest.raises(ValueError):
            tokpack.encode_bin(str(bin5), str(tmp_path / "bad_bbt.tpk"), "uint16", vocab_size=32, block_tokens=bad_bt)


def test_encode_array_non_contiguous_and_big_endian(tmp_path: Path) -> None:
    base16 = _sample_u16(4096, vocab_size=4096, seed=17)
    strided = base16[::2]
    assert not strided.flags.c_contiguous
    tpk_strided = tmp_path / "strided.tpk"
    tokpack.encode_array(strided, str(tpk_strided), vocab_size=4096, block_tokens=512)
    np.testing.assert_array_equal(tokpack.TpkShard(str(tpk_strided)).read_all(), strided)

    be16 = base16.astype(">u2")
    tpk_be16 = tmp_path / "be16.tpk"
    tokpack.encode_array(be16, str(tpk_be16), vocab_size=4096, block_tokens=512)
    np.testing.assert_array_equal(tokpack.TpkShard(str(tpk_be16)).read_all(), base16)

    base32 = _sample_u32(1024, vocab_size=131072, seed=23)
    be32 = base32.astype(">u4")
    tpk_be32 = tmp_path / "be32.tpk"
    tokpack.encode_array(be32, str(tpk_be32), vocab_size=131072, block_tokens=512)
    np.testing.assert_array_equal(tokpack.TpkShard(str(tpk_be32)).read_all(), base32)


def test_pytorch_dataset_edge_cases(tmp_path: Path) -> None:
    # Single path string or PathLike must raise TypeError instead of iterating chars
    empty_tpk = tmp_path / "empty.tpk"
    short_tpk = tmp_path / "short.tpk"
    u32_tpk = tmp_path / "u32_ds.tpk"

    tokpack.encode_array(np.empty(0, dtype=np.uint16), str(empty_tpk), vocab_size=1024, block_tokens=256)
    tokpack.encode_array(_sample_u16(50, vocab_size=1024, seed=3), str(short_tpk), vocab_size=1024, block_tokens=256)
    arr32 = _sample_u32(300, vocab_size=131072, seed=5)  # 2 samples of 128
    tokpack.encode_array(arr32, str(u32_tpk), vocab_size=131072, block_tokens=128)

    with pytest.raises(TypeError):
        TpkDataset(str(u32_tpk), seq_len=128)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TpkDataset(u32_tpk, seq_len=128)  # type: ignore[arg-type]

    ds = TpkDataset([empty_tpk, short_tpk, u32_tpk], seq_len=128)
    assert len(ds) == 2

    t0 = ds[0]
    t1 = ds[1]
    assert t0.dtype == torch.int64 and t0.shape == (128,)
    assert t1.dtype == torch.int64 and t1.shape == (128,)
    np.testing.assert_array_equal(t0.numpy(), arr32[:128].astype(np.int64))
    np.testing.assert_array_equal(t1.numpy(), arr32[128:256].astype(np.int64))
    assert (t0 > 65535).any()

    with pytest.raises(IndexError):
        _ = ds[2]
    with pytest.raises(IndexError):
        _ = ds[-3]


def test_cli_inspect_json_overflow_and_corrupt_decode(tmp_path: Path) -> None:
    arr = _sample_u16(8_500, vocab_size=50257, seed=19)
    src_bin = tmp_path / "cli_src.bin"
    tpk_path = tmp_path / "cli_src.tpk"
    src_bin.write_bytes(arr.astype("<u2").tobytes())

    tokpack.encode_bin(str(src_bin), str(tpk_path), "uint16", vocab_size=50257, block_tokens=4096)

    insp_json = subprocess.run(
        [sys.executable, "-m", "tokpack.cli", "inspect", str(tpk_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert insp_json.returncode == 0, insp_json.stderr
    parsed = json.loads(insp_json.stdout)
    assert parsed["total_tokens"] == 8500
    assert parsed["dtype"] == "uint16"
    assert parsed["num_blocks"] == 3
    assert parsed["vocab_size"] == 50257

    # >= 2**32 CLI flags exit cleanly with code 1 and no traceback
    bad_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "tokpack.cli",
            "encode",
            str(src_bin),
            str(tmp_path / "nope.tpk"),
            "--dtype",
            "uint16",
            "--vocab-size",
            str(1 << 32),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cli.returncode == 1
    assert "Traceback" not in bad_cli.stderr

    # Corrupt compressed block payload (block 2) so decode fails mid-stream and leaves no partial file
    raw = bytearray(tpk_path.read_bytes())
    footer_offset = int.from_bytes(raw[-8:], "little")
    # Overwrite trailing bytes of block 2 payload to guarantee CorruptBlock
    raw[footer_offset - 8 : footer_offset - 2] = b"\xff" * 6
    corrupt_tpk = tmp_path / "corrupt_decode.tpk"
    corrupt_tpk.write_bytes(raw)

    out_dir = tmp_path / "decode_out"
    out_dir.mkdir()
    out_bin = out_dir / "partial.bin"
    dec_bad = subprocess.run(
        [sys.executable, "-m", "tokpack.cli", "decode", str(corrupt_tpk), str(out_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dec_bad.returncode != 0
    assert "Traceback" not in dec_bad.stderr
    assert not out_bin.exists()
    assert list(out_dir.iterdir()) == []


def test_cli_decode_rejects_sha256_mismatch(tmp_path: Path) -> None:
    arr = _sample_u16(8_500, vocab_size=50257, seed=29)
    tpk_path = tmp_path / "valid.tpk"
    tokpack.encode_array(arr, str(tpk_path), vocab_size=50257, block_tokens=4096)

    # Flip a byte inside the stored header SHA-256 (bytes 33..65) so block decoding
    # succeeds and the streaming SHA-256 check in `tokpack decode` is isolated.
    raw = bytearray(tpk_path.read_bytes())
    raw[33] ^= 0xFF
    bad_sha_tpk = tmp_path / "bad_sha.tpk"
    bad_sha_tpk.write_bytes(raw)

    out_dir = tmp_path / "decode_sha_out"
    out_dir.mkdir()
    out_bin = out_dir / "decoded.bin"
    proc = subprocess.run(
        [sys.executable, "-m", "tokpack.cli", "decode", str(bad_sha_tpk), str(out_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "checksum mismatch" in proc.stderr.lower()
    assert "Traceback" not in proc.stderr
    assert not out_bin.exists()
    assert list(out_dir.iterdir()) == []


def test_benchmark_harness_smoke(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "benchmarks" / "bench_layer1.py"
    json_out = tmp_path / "bench_smoke.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--synthetic-mb",
            "2",
            "--seek-iters",
            "100",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json_out.exists()

    report = json.loads(json_out.read_text(encoding="utf-8"))
    codecs = report["codecs"]
    expected_codecs = [
        "raw_u16",
        "lz4",
        "snappy",
        "zstd_block_4k",
        "zstd_whole_l3",
        "zstd_whole_l19",
        "tokpack_v1",
        "tokpack_v2",
    ]
    assert list(codecs.keys()) == expected_codecs

    for name in expected_codecs:
        entry = codecs[name]
        assert entry["sha256_ok"] is True, f"{name} failed SHA-256"
        assert entry["compressed_bytes"] > 0
        assert entry["decode_1t_mb_s"] > 0

    for tz_name in ("tokpack_v1", "tokpack_v2"):
        assert codecs[tz_name]["compressed_bytes"] < codecs["raw_u16"]["compressed_bytes"]
        assert codecs[tz_name]["compressed_bytes"] < codecs["zstd_block_4k"]["compressed_bytes"]
        assert codecs[tz_name]["decode_mt_mb_s"] > 0
        assert codecs[tz_name]["decode_read_all_mb_s"] > 0
        assert codecs[tz_name]["seek_p50_ms"] is not None
    assert codecs["zstd_block_4k"]["decode_mt_mb_s"] > 0
    assert codecs["zstd_block_4k"]["seek_p50_ms"] is not None
    assert codecs["raw_u16"]["seek_p50_ms"] is not None
    for non_seekable in ("lz4", "snappy", "zstd_whole_l3", "zstd_whole_l19"):
        assert codecs[non_seekable]["seek_p50_ms"] is None
        assert codecs[non_seekable]["seek_p99_ms"] is None


def test_benchmark_harness_include_hostile_smoke(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "benchmarks" / "bench_layer1.py"
    json_out = tmp_path / "bench_hostile_smoke.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--synthetic-mb",
            "1",
            "--seek-iters",
            "20",
            "--include-hostile",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json_out.exists()

    report = json.loads(json_out.read_text(encoding="utf-8"))
    codecs = report["codecs"]
    hostile_codecs = [
        "bitpack_raw",
        "order0_shannon_bound",
        "byte_shuffle_zstd_block",
        "zstd_block_l19",
        "zstd_dict_block_l19",
        "brotli_block_l6",
        "xz_whole",
    ]
    for name in hostile_codecs:
        assert name in codecs, f"missing hostile codec: {name}"
        assert codecs[name]["sha256_ok"] is True, f"{name} failed SHA-256"
        assert codecs[name]["compressed_bytes"] > 0

    assert codecs["bitpack_raw"]["decode_1t_mb_s"] > 0
    assert codecs["bitpack_raw"]["decode_1t_mtok_s"] > 0
    assert codecs["bitpack_raw"]["seek_p50_ms"] is not None
    assert codecs["tokpack_v2"]["decode_1t_mtok_s"] > 0
    assert report["metadata"]["tpk_model_bytes"]["tokpack_v2"] > 0
    assert report["metadata"]["zstd_dict_bytes"] > 0

    shannon = codecs["order0_shannon_bound"]
    assert shannon["decode_1t_mb_s"] is None
    assert shannon["decode_1t_mtok_s"] is None
    assert shannon["decode_mt_mb_s"] is None
    assert shannon["seek_p50_ms"] is None
    assert shannon["seek_p99_ms"] is None
    assert shannon["peak_alloc_mb"] is None
    assert shannon["peak_rss_mb"] is None
    assert shannon["rss_delta_mb"] is None
    assert "| `order0_shannon_bound` |" in proc.stdout
    assert "| `bitpack_raw` |" in proc.stdout

    # Also test uint32 (18-bit bitpack), --zstd-dict-kb, and --raw-text
    raw_text_file = tmp_path / "sample.txt"
    raw_text_file.write_text("The quick brown fox jumps over the lazy dog.\n" * 4000, encoding="utf-8")
    json_u32 = tmp_path / "bench_u32_text.json"
    proc_u32 = subprocess.run(
        [
            sys.executable,
            str(script),
            "--synthetic-mb",
            "1",
            "--dtype",
            "uint32",
            "--vocab-size",
            "200019",
            "--zstd-dict-kb",
            "256",
            "--raw-text",
            str(raw_text_file),
            "--seek-iters",
            "10",
            "--include-hostile",
            "--json-out",
            str(json_u32),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_u32.returncode == 0, proc_u32.stderr
    rep_u32 = json.loads(json_u32.read_text(encoding="utf-8"))
    assert rep_u32["metadata"]["bitpack_bits"] == 18
    assert rep_u32["codecs"]["bitpack_raw"]["sha256_ok"] is True
    assert 55.0 < rep_u32["codecs"]["bitpack_raw"]["pct_of_raw"] < 57.5
    assert "raw_text_baselines" in rep_u32
    assert rep_u32["raw_text_baselines"]["codecs"]["utf8_zstd_block_l3"]["sha256_ok"] is True
    assert rep_u32["raw_text_baselines"]["codecs"]["utf8_zstd_dict_block_l19"]["sha256_ok"] is True
    assert rep_u32["raw_text_baselines"]["codecs"]["utf8_zstd_l19"]["sha256_ok"] is True

    for seekable_hostile in (
        "byte_shuffle_zstd_block",
        "zstd_block_l19",
        "zstd_dict_block_l19",
        "brotli_block_l6",
    ):
        assert codecs[seekable_hostile]["decode_1t_mb_s"] > 0
        assert codecs[seekable_hostile]["decode_mt_mb_s"] > 0
        assert codecs[seekable_hostile]["seek_p50_ms"] is not None
        assert codecs[seekable_hostile]["seek_p99_ms"] is not None

    assert codecs["xz_whole"]["decode_1t_mb_s"] > 0
    assert codecs["xz_whole"]["decode_mt_mb_s"] is None
    assert codecs["xz_whole"]["seek_p50_ms"] is None
    assert codecs["xz_whole"]["seek_p99_ms"] is None


def test_benchmark_harness_cli_download_fineweb_flag() -> None:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "benchmarks" / "bench_layer1.py"

    help_proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--download-fineweb-mb" in help_proc.stdout

    spec = importlib.util.spec_from_file_location("bench_layer1", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_layer1"] = mod
    try:
        spec.loader.exec_module(mod)
        args = mod._parse_args(["--download-fineweb-mb", "4"])
        assert args.download_fineweb_mb == 4.0
        assert args.synthetic_mb is None
        assert args.input is None

        with pytest.raises(SystemExit):
            mod._parse_args(["--download-fineweb-mb", "4", "--synthetic-mb", "2"])
        for bad_flag in (
            ["--synthetic-mb", "2", "--block-tokens", "0"],
            ["--synthetic-mb", "2", "--seek-iters", "0"],
            ["--synthetic-mb", "2", "--vocab-size", "0"],
            ["--synthetic-mb", "2", "--raw-utf8-bytes", "0"],
            ["--synthetic-mb", "0"],
            ["--download-fineweb-mb", "0"],
        ):
            with pytest.raises(SystemExit):
                mod._parse_args(bad_flag)
    finally:
        sys.modules.pop("bench_layer1", None)


def test_benchmark_fineweb_download_validation_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import struct

    import requests

    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "benchmarks" / "bench_layer1.py"
    spec = importlib.util.spec_from_file_location("bench_layer1_fw", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_layer1_fw"] = mod
    try:
        spec.loader.exec_module(mod)

        # Reject empty --input cleanly
        empty_bin = tmp_path / "empty.bin"
        empty_bin.write_bytes(b"")
        empty_proc = subprocess.run(
            [sys.executable, str(script), "--input", str(empty_bin)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert empty_proc.returncode == 1
        assert "empty" in empty_proc.stderr.lower()

        with pytest.raises(ValueError, match="uint16"):
            mod._download_fineweb_tokens(tmp_path / "u32.bin", 0.01, "uint32", 50257)
        with pytest.raises(ValueError, match="50257"):
            mod._download_fineweb_tokens(tmp_path / "small_v.bin", 0.01, "uint16", 32000)

        # Build two tiny synthetic FineWeb-formatted shards (1024-byte header + uint16 payload)
        shard1_toks = np.arange(100, 100 + 256, dtype="<u2").tobytes()
        shard2_toks = np.arange(500, 500 + 512, dtype="<u2").tobytes()

        def _make_shard(ntok: int, payload: bytes) -> bytes:
            hdr = bytearray(1024)
            hdr[:12] = struct.pack("<3i", 20240520, 1, ntok)
            return bytes(hdr) + payload

        shards = {
            "fineweb_train_000001.bin": _make_shard(256, shard1_toks),
            "fineweb_train_000002.bin": _make_shard(512, shard2_toks),
        }

        class FakeResp:
            def __init__(self, status_code: int, body: bytes, headers: dict[str, str] | None = None):
                self.status_code = status_code
                self._body = body
                self.headers = headers or {}

            def iter_content(self, chunk_size: int = 1024):
                for i in range(0, len(self._body), chunk_size):
                    yield self._body[i : i + chunk_size]

            def close(self) -> None:
                pass

        attempts = {"count": 0}
        sleeps: list[float] = []

        class FakeSession:
            def get(self, url: str, headers: dict[str, str], stream: bool, timeout: float):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    return FakeResp(429, b"", {"Retry-After": "0.1"})
                name = url.rsplit("/", 1)[-1]
                rng_spec = headers["Range"].removeprefix("bytes=")
                start_s, end_s = rng_spec.split("-")
                data = shards[name][int(start_s) : int(end_s) + 1]
                return FakeResp(206, data)

            def close(self) -> None:
                pass

        monkeypatch.setattr(requests, "Session", FakeSession)
        monkeypatch.setattr(mod.time, "sleep", lambda s: sleeps.append(s))

        # Request 1024 bytes (512 uint16 tokens = 1024/1048576 MiB) -> spans shard 1 (512 B) + shard 2 (512 B)
        dst = tmp_path / "fw.bin"
        ntok, nbytes, utf8_b, sha = mod._download_fineweb_tokens(
            dst, 1024 / (1024 * 1024), "uint16", 50257
        )
        assert ntok == 512
        assert nbytes == 1024
        assert utf8_b is None
        assert len(sha) == 64
        assert sleeps == [1.0]  # max(Retry-After=0.1, backoff=1.0)
        assert dst.read_bytes() == shard1_toks + shard2_toks[:512]

        # Truncated Range response must fail loudly
        class TruncatedSession:
            def get(self, url: str, headers: dict[str, str], stream: bool, timeout: float):
                return FakeResp(206, b"\x00" * 10)

            def close(self) -> None:
                pass

        monkeypatch.setattr(requests, "Session", TruncatedSession)
        with pytest.raises(RuntimeError, match="truncated"):
            mod._download_fineweb_tokens(tmp_path / "trunc.bin", 1024 / (1024 * 1024), "uint16", 50257)
    finally:
        sys.modules.pop("bench_layer1_fw", None)


def test_import_tokpack_does_not_import_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, tokpack; "
                "from tokpack import TpkShard; "
                "assert 'torch' not in sys.modules, 'torch was imported eagerly'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    # Lazy access via `tokpack.TpkDataset` and `from tokpack import TpkDataset` still works.
    lazy_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, tokpack; "
                "assert 'torch' not in sys.modules; "
                "ds_cls = tokpack.TpkDataset; "
                "from tokpack import TpkDataset; "
                "assert ds_cls is TpkDataset; "
                "assert 'torch' in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert lazy_proc.returncode == 0, lazy_proc.stderr + lazy_proc.stdout

    with pytest.raises(AttributeError):
        _ = getattr(tokpack, "nonexistent_attribute_for_pep562")


def test_import_tokpack_when_torch_blocked() -> None:
    script = """
import sys
sys.modules["torch"] = None
import tokpack
from tokpack import TpkShard
assert TpkShard is tokpack.TpkShard
assert "TpkDataset" not in tokpack.__all__
assert hasattr(tokpack, "TpkDataset") is False
assert getattr(tokpack, "TpkDataset", None) is None
try:
    from tokpack import TpkDataset
    raise AssertionError("expected ImportError")
except ImportError:
    pass
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_pytorch_dataset_pid_guard_resets_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    arr1 = _sample_u16(512, vocab_size=4096, seed=31)  # 4 samples of 128
    arr2 = _sample_u16(512, vocab_size=4096, seed=32)  # 4 samples of 128
    p1 = tmp_path / "pid_shard1.tpk"
    p2 = tmp_path / "pid_shard2.tpk"
    tokpack.encode_array(arr1, str(p1), vocab_size=4096, block_tokens=256)
    tokpack.encode_array(arr2, str(p2), vocab_size=4096, block_tokens=256)

    ds = TpkDataset([str(p1), str(p2)], seq_len=128)
    s0 = ds[0]
    s4 = ds[4]
    np.testing.assert_array_equal(s0.numpy(), arr1[:128].astype(np.int64))
    np.testing.assert_array_equal(s4.numpy(), arr2[:128].astype(np.int64))

    old_shard0 = ds._shards[0]
    old_shard1 = ds._shards[1]
    assert old_shard0 is not None and old_shard1 is not None
    orig_pid = ds._pid

    monkeypatch.setattr(os, "getpid", lambda: orig_pid + 1)

    after0 = ds[0]
    assert ds._pid == orig_pid + 1
    assert ds._shards[0] is not None
    assert ds._shards[0] is not old_shard0
    assert ds._shards[1] is None
    np.testing.assert_array_equal(after0.numpy(), arr1[:128].astype(np.int64))


def test_pytorch_dataset_fork_pid_guard(tmp_path: Path) -> None:
    import multiprocessing as mp

    if "fork" not in mp.get_all_start_methods():
        pytest.skip("fork start method not available on this platform")

    arr = _sample_u16(1024, vocab_size=4096, seed=31)  # 8 samples of 128
    shard_path = tmp_path / "fork_shard.tpk"
    tokpack.encode_array(arr, str(shard_path), vocab_size=4096, block_tokens=256)

    script = """
import os
import sys
import numpy as np
from tokpack import TpkDataset

ds = TpkDataset([sys.argv[1]], seq_len=128)
parent_sample = ds[0].numpy().copy()
parent_pid = os.getpid()
assert ds._shards[0] is not None
assert ds._pid == parent_pid

pid = os.fork()
if pid == 0:
    try:
        old_shard = ds._shards[0]
        assert old_shard is not None
        child_sample = ds[0].numpy()
        assert ds._pid == os.getpid() != parent_pid
        assert ds._shards[0] is not None
        assert ds._shards[0] is not old_shard
        np.testing.assert_array_equal(child_sample, parent_sample)
        os._exit(0)
    except BaseException as exc:
        print(repr(exc), file=sys.stderr)
        os._exit(1)
else:
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0, f"child failed with status {status}"
"""

    proc = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", script, str(shard_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_codec_bigram_lz_roundtrip_u16_u32_and_cli(tmp_path: Path) -> None:
    # Build repetitive text-like u16 and u32 token streams
    rng = np.random.default_rng(123)
    phrase = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.uint16)
    chunks_u16 = []
    for _ in range(1250):
        if rng.random() < 0.65:
            chunks_u16.append(phrase)
        else:
            chunks_u16.append(rng.integers(0, 4096, size=8, dtype=np.uint16))
    arr_u16 = np.concatenate(chunks_u16)[:10_000]

    arr_u32 = _sample_u32(9_500, vocab_size=131_072, seed=456)

    # 1. Both codecs via encode_array + TpkShard.codec + TpkDataset
    for codec_name, expected_prob_bits in (("bigram_lz", 13), ("rans_order0", 14)):
        tpk_u16 = tmp_path / f"u16_{codec_name}.tpk"
        meta16 = tokpack.encode_array(
            arr_u16, str(tpk_u16), vocab_size=4096, block_tokens=4096, codec=codec_name
        )
        assert meta16["codec"] == codec_name
        assert meta16["prob_bits"] == expected_prob_bits

        shard16 = tokpack.TpkShard(str(tpk_u16))
        assert shard16.codec == codec_name
        assert shard16.prob_bits == expected_prob_bits
        assert shard16.verify() is True
        np.testing.assert_array_equal(shard16.read_all(), arr_u16)
        np.testing.assert_array_equal(shard16.read_range(4090, 20), arr_u16[4090:4110])

        tpk_u32 = tmp_path / f"u32_{codec_name}.tpk"
        meta32 = tokpack.encode_array(
            arr_u32, str(tpk_u32), vocab_size=131_072, block_tokens=4096, codec=codec_name
        )
        assert meta32["codec"] == codec_name
        shard32 = tokpack.TpkShard(str(tpk_u32))
        assert shard32.codec == codec_name
        assert shard32.verify() is True
        np.testing.assert_array_equal(shard32.read_all(), arr_u32)

    # Mixed v1 + v2 shards in one TpkDataset
    ds = TpkDataset(
        [str(tmp_path / "u16_rans_order0.tpk"), str(tmp_path / "u16_bigram_lz.tpk")],
        seq_len=128,
    )
    assert len(ds) == 2 * (10_000 // 128)
    np.testing.assert_array_equal(ds[0].numpy(), arr_u16[:128].astype(np.int64))
    np.testing.assert_array_equal(
        ds[10_000 // 128].numpy(), arr_u16[:128].astype(np.int64)
    )

    # 2. Invalid codec raises ValueError
    with pytest.raises(ValueError, match="codec"):
        tokpack.encode_array(arr_u16, str(tmp_path / "bad.tpk"), vocab_size=4096, codec="nope")  # type: ignore[arg-type]

    src_bin = tmp_path / "cli_v2.bin"
    src_bin.write_bytes(arr_u16.astype("<u2").tobytes())
    with pytest.raises(ValueError, match="codec"):
        tokpack.encode_bin(
            str(src_bin), str(tmp_path / "bad_bin.tpk"), "uint16", vocab_size=4096, codec="nope"  # type: ignore[arg-type]
        )

    # 3. CLI --codec bigram_lz / rans_order0 + default + inspect
    for cli_codec in (None, "bigram_lz", "rans_order0"):
        out_tpk = tmp_path / f"cli_{cli_codec or 'default'}.tpk"
        cmd = [
            sys.executable,
            "-m",
            "tokpack.cli",
            "encode",
            str(src_bin),
            str(out_tpk),
            "--dtype",
            "uint16",
            "--vocab-size",
            "4096",
            "--block-tokens",
            "4096",
        ]
        if cli_codec is not None:
            cmd.extend(["--codec", cli_codec])
        enc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert enc.returncode == 0, enc.stderr

        expected_codec = cli_codec or "bigram_lz"
        insp = subprocess.run(
            [sys.executable, "-m", "tokpack.cli", "inspect", str(out_tpk), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert insp.returncode == 0, insp.stderr
        parsed = json.loads(insp.stdout)
        assert parsed["codec"] == expected_codec

        insp_human = subprocess.run(
            [sys.executable, "-m", "tokpack.cli", "inspect", str(out_tpk)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert insp_human.returncode == 0, insp_human.stderr
        assert f"codec: {expected_codec}" in insp_human.stdout


def test_tpk_memmap_indexing_slicing_pickle_and_fork(tmp_path: Path) -> None:
    import pickle

    arr = _sample_u32(10_000, vocab_size=131_072, seed=91)
    shard_path = tmp_path / "mm_u32.tpk"
    tokpack.encode_array(arr, shard_path, vocab_size=131_072, block_tokens=4096)

    with tokpack.open_memmap(shard_path) as mm:
        assert len(mm) == len(arr)
        assert mm.shape == (len(arr),)
        assert mm.ndim == 1
        assert mm.size == len(arr)
        assert mm.nbytes == arr.nbytes
        assert mm.dtype == np.dtype("<u4")
        assert mm.verify() is True

        # Scalar indexing (positive, negative, np.integer)
        assert mm[0] == arr[0]
        assert mm[4095] == arr[4095]
        assert mm[4096] == arr[4096]
        assert mm[-1] == arr[-1]
        assert mm[np.int64(5000)] == arr[5000]

        # Slices across block boundaries, stepped slices, reverse slices, empty slices
        for sl in (
            slice(0, 10),
            slice(4090, 4120),
            slice(-50, None),
            slice(None, 25),
            slice(100, 5000, 7),
            slice(5000, 100, -7),
            slice(10, 0, -1),
            slice(5, 5),
            slice(50, 10),
            slice(0, 10, -1),
        ):
            np.testing.assert_array_equal(mm[sl], arr[sl])

        # Full array protocol
        np.testing.assert_array_equal(np.asarray(mm), arr)
        np.testing.assert_array_equal(np.asarray(mm, dtype=np.int64), arr.astype(np.int64))

        # Bounds and type checks
        with pytest.raises(IndexError):
            _ = mm[len(arr)]
        with pytest.raises(IndexError):
            _ = mm[-len(arr) - 1]
        with pytest.raises(TypeError):
            _ = mm[True]  # type: ignore[index]
        with pytest.raises(TypeError):
            _ = mm["0"]  # type: ignore[index]

        # Pickle roundtrip
        mm_rt = pickle.loads(pickle.dumps(mm))
        np.testing.assert_array_equal(mm_rt[4090:4120], arr[4090:4120])


def test_encode_hf_dataset_and_trainer_dict_mode(tmp_path: Path) -> None:
    rows = [
        {"input_ids": [10, 20, 30, 40], "text": "a"},
        {"input_ids": [], "text": "empty"},
        {"input_ids": np.array([50, 60, 70], dtype=np.int64), "text": "b"},
        {"input_ids": [80, 90, 100, 110, 120], "text": "c"},
    ]
    out_tpk = tmp_path / "hf_packed.tpk"
    meta = tokpack.encode_hf_dataset(
        rows,
        out_tpk,
        vocab_size=200_019,
        column="input_ids",
        eos_token_id=199_999,
        block_tokens=4096,
    )
    assert meta["dtype"] == "uint32"
    expected = np.array(
        [10, 20, 30, 40, 199_999, 50, 60, 70, 199_999, 80, 90, 100, 110, 120, 199_999],
        dtype=np.uint32,
    )
    shard = tokpack.TpkShard(out_tpk)
    assert shard.verify() is True
    np.testing.assert_array_equal(shard.read_all(), expected)

    # TpkDataset return_dict=True for Hugging Face Trainer compatibility
    ds = TpkDataset([out_tpk], seq_len=5, return_dict=True)
    assert len(ds) == 3
    sample0 = ds[0]
    assert isinstance(sample0, dict)
    assert set(sample0.keys()) == {"input_ids", "labels"}
    np.testing.assert_array_equal(sample0["input_ids"].numpy(), expected[:5].astype(np.int64))
    np.testing.assert_array_equal(sample0["labels"].numpy(), expected[:5].astype(np.int64))

    # Validation edge cases
    with pytest.raises(KeyError, match="missing_col"):
        tokpack.encode_hf_dataset(rows, tmp_path / "bad_col.tpk", vocab_size=1000, column="missing_col")
    with pytest.raises(ValueError, match="out of range"):
        tokpack.encode_hf_dataset([{"input_ids": [1000]}], tmp_path / "bad_tok.tpk", vocab_size=1000)
    with pytest.raises(ValueError, match="eos_token_id"):
        tokpack.encode_hf_dataset(rows, tmp_path / "bad_eos.tpk", vocab_size=1000, eos_token_id=1000)

    # Empty iterable produces valid empty shard
    empty_tpk = tmp_path / "hf_empty.tpk"
    empty_meta = tokpack.encode_hf_dataset([], empty_tpk, vocab_size=50257)
    assert empty_meta["total_tokens"] == 0
    assert empty_meta["dtype"] == "uint16"
    assert tokpack.TpkShard(empty_tpk).verify() is True
