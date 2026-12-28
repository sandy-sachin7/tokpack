# Format compatibility policy

This document defines the stability guarantees, codec registry, and verification contract for the `.tpk` container format (`TPK1`, version `1`).

## Backward compatibility for `TPK1`

Every `.tpk` shard written with magic bytes `TPK1` and `version = 1` remains readable across all `0.x` and `1.x` releases of `tokpack`.

- Existing readers decode shards written by earlier or later `0.x` and `1.x` encoders without migration or re-encoding, provided the `codec` ID in the header is registered for that version.
- Any breaking change to the 65-byte header layout, trailer layout, or existing codec wire semantics requires bumping the format `version` field (and magic string if container framing changes), never mutating `TPK1` version `1` in place.
- New compression methods must use a new `codec` ID rather than altering the behavior of an existing codec ID.

## Codec ID registry and fail-closed validation

The 1-byte `codec` field in the `TPK1` header identifies the block and model encoding:

| `codec` ID | Rust `CodecId` | Python name | Status |
| ---: | --- | --- | --- |
| `1` | `RansOrder0` | `rans_order0` | Stable (v1) |
| `2` | `BigramLzRans` | `bigram_lz` | Stable (v1) |
| `0`, `3..=255` | Reserved | - | Unassigned (must reject) |

Readers must fail closed with an explicit error on any unrecognized or malformed input. Silent fallback, truncation recovery, and ignoring unknown fields are prohibited:

- Reject unknown `magic` bytes (anything other than `TPK1`) and unsupported `version` values (anything other than `1`).
- Reject unknown `dtype` IDs (anything other than `1` for `uint16` or `2` for `uint32`), unknown `codec` IDs, and out-of-range `prob_bits` (`8..=14`, and strictly `13` for `BigramLzRans`).
- Reject headers whose `vocab_size`, `block_tokens`, `total_tokens`, or `num_blocks` violate bounds or block-count invariants (`num_blocks == ceil(total_tokens / block_tokens)`).
- Reject non-monotonic, out-of-bounds, or under-sized `BlockIndex` offsets, as well as malformed `FreqModel` or `BigramLzModel` sections (non-ascending symbols, frequency sums not equal to `1 << prob_bits`, duplicate `rank_to_tok` entries, or invalid bigram row bounds).
- Reject blocks whose final rANS lane states do not equal `RANS_L` (`65536`), that leave unconsumed bytes or non-zero padding bits in `extra_bits`, or that reference out-of-vocab tokens or invalid LZ77 distances.

## Independent implementation contract

Three artifacts define and verify the `TPK1` wire format independently of any single encoder:

1. [docs/FORMAT.md](FORMAT.md): The byte-level wire specification for the `TPK1` header, `BlockIndex`, `RansOrder0`, and `BigramLzRans`.
2. [tests/vectors/](../tests/vectors/): Deterministic golden `.tpk` shards covering empty shards, `RansOrder0`, `BigramLzRans`, `uint16`, and `uint32`, pinned by [tests/vectors/manifest.json](../tests/vectors/manifest.json).
3. [reference/tpk_ref_decode.py](../reference/tpk_ref_decode.py): A zero-dependency, pure-Python standard-library reference decoder that parses, decodes, and SHA-256-verifies `.tpk` files without importing `tokpack`, `numpy`, or Rust code.

Changes to the wire format or readers must keep all three artifacts in sync and pass cross-verification in [tests/python/test_reference_decoder.py](../tests/python/test_reference_decoder.py).

## Untrusted input security boundary

`.tpk` containers are treated as untrusted inputs:

- **Fallible allocations and upfront bounds**: Header fields (`MAX_VOCAB_SIZE = 16_777_216`, `MAX_BLOCK_TOKENS = 16_777_216`), bigram limits (`MAX_BIGRAM_ENTRIES = 1_048_576`, `MAX_BIGRAM_K = 64`), and bounded reads prevent untrusted metadata from triggering unbounded memory allocations or panics.
- **Full-stream SHA-256 and footer CRC-32 integrity**: The header stores the SHA-256 digest of the uncompressed little-endian token stream. `v1.0.0` footers append per-block IEEE CRC-32 checksums and a `metadata_crc32` over `header[0..65] || model_bytes`, verified on every local and remote partial read (legacy `TPK1` footers without CRCs remain readable). `TpkReader::verify_sha256()`, `TpkShard.verify()`, `tokpack decode`, and `decode_tpk_file()` verify the full decoded byte stream against `header.sha256`.
- **Continuous fuzzing**: The parser and decoder surface is exercised under `cargo-fuzz` (`fuzz/fuzz_targets/fuzz_tpk_reader.rs`) to enforce panic-free, OOM-safe, fail-closed handling on arbitrary byte mutations.
