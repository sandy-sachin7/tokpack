"""Command-line interface for encoding, decoding, inspecting, and verifying .tpk shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence

from . import TpkShard, encode_bin


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tokpack",
        description="Block-indexed token-native lossless compression CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    enc = sub.add_parser("encode", help="Encode a raw .bin token file into .tpk")
    enc.add_argument("src_bin", help="Input little-endian token .bin file")
    enc.add_argument("dst_tpk", help="Output .tpk file path")
    enc.add_argument(
        "--dtype",
        choices=("uint16", "uint32"),
        required=True,
        help="Token integer width in the input .bin file",
    )
    enc.add_argument("--vocab-size", type=int, required=True, help="Vocabulary size")
    enc.add_argument(
        "--block-tokens",
        type=int,
        default=4096,
        help="Tokens per compressed block (default: 4096)",
    )
    enc.add_argument(
        "--codec",
        choices=("bigram_lz", "rans_order0"),
        default="bigram_lz",
        help="Compression codec (default: bigram_lz)",
    )

    dec = sub.add_parser("decode", help="Decode a .tpk file back to raw little-endian .bin")
    dec.add_argument("src_tpk", help="Input .tpk file path")
    dec.add_argument("dst_bin", help="Output raw .bin file path")

    insp = sub.add_parser("inspect", help="Print .tpk shard header metadata")
    insp.add_argument("path", help="Path to .tpk shard")
    insp.add_argument("--json", action="store_true", help="Emit JSON output")

    ver = sub.add_parser("verify", help="Verify .tpk blocks and SHA-256 checksum")
    ver.add_argument("path", help="Path to .tpk shard")

    return parser


def _cmd_encode(args: argparse.Namespace) -> int:
    meta = encode_bin(
        args.src_bin,
        args.dst_tpk,
        args.dtype,
        vocab_size=args.vocab_size,
        block_tokens=args.block_tokens,
        codec=args.codec,
    )
    print(
        f"encoded {meta['total_tokens']} {meta['dtype']} tokens "
        f"({meta['raw_bytes']} -> {meta['compressed_bytes']} bytes, "
        f"ratio {meta['ratio']:.2f}x) -> {meta['path']}"
    )
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    shard = TpkShard(args.src_tpk)
    dst_path = os.fspath(args.dst_bin)
    dst_dir = os.path.dirname(os.path.abspath(dst_path)) or "."
    tmp_path: str | None = None
    digest = hashlib.sha256()
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst_dir,
            prefix=".tokpack_decode_",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            for block_idx in range(shard.num_blocks):
                block = shard.read_block(block_idx)
                with memoryview(block).cast("B") as raw_bytes:
                    digest.update(raw_bytes)
                    f.write(raw_bytes)
        if digest.hexdigest() != shard.sha256:
            raise ValueError("SHA-256 checksum mismatch")
        os.replace(tmp_path, dst_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    print(f"decoded {shard.total_tokens} {shard.dtype} tokens -> {args.dst_bin}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    shard = TpkShard(args.path)
    elem_bytes = 2 if shard.dtype == "uint16" else 4
    raw_bytes = shard.total_tokens * elem_bytes
    compressed_bytes = os.path.getsize(args.path)
    ratio = raw_bytes / compressed_bytes if compressed_bytes else 0.0
    info = {
        "path": shard.path,
        "dtype": shard.dtype,
        "codec": shard.codec,
        "vocab_size": shard.vocab_size,
        "block_tokens": shard.block_tokens,
        "total_tokens": shard.total_tokens,
        "num_blocks": shard.num_blocks,
        "prob_bits": shard.prob_bits,
        "sha256": shard.sha256,
        "raw_bytes": raw_bytes,
        "compressed_bytes": compressed_bytes,
        "ratio": round(ratio, 4),
    }
    if shard.tensor_shape is not None:
        info["tensor_shape"] = list(shard.tensor_shape)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        for key, value in info.items():
            print(f"{key}: {value}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    shard = TpkShard(args.path)
    if shard.verify():
        print(f"OK {shard.path} ({shard.total_tokens} tokens, sha256={shard.sha256})")
        return 0
    print(f"FAILED {shard.path}: checksum or block corruption detected", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "encode":
            return _cmd_encode(args)
        if args.command == "decode":
            return _cmd_decode(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "verify":
            return _cmd_verify(args)
    except (OSError, ValueError, IndexError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
