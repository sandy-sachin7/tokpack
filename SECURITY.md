# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| `0.1.x` (`main`) | Yes |

## Threat model for `.tpk` files

`tokpack` treats untrusted `.tpk` files as potentially hostile inputs. The parser and decoders enforce these invariants:

- Zero `unsafe` code in all format parsers, model deserializers, and rANS or Bigram-LZ block decoders.
- Upfront bounds and allocation caps before reading variable-length sections (`MAX_VOCAB_SIZE = 16_777_216`, `MAX_BLOCK_TOKENS = 16_777_216`, `MAX_BIGRAM_ENTRIES = 1_048_576`, `MAX_BIGRAM_K = 64`, bounded `read_exact_bounded` reads, and capped thread-local decode scratch `MAX_RETAINED_DECODE_SCRATCH = 65_536`).
- Typed `TokpackError` returns instead of panics on truncated files, bad magic bytes, non-monotonic block indices, out-of-vocab tokens, or invalid LZ distances.
- Full-stream SHA-256 verification in `TpkReader::verify_sha256()`, `TpkShard.verify()`, and `tokpack decode`.

Any untrusted `.tpk` input that causes a panic, out-of-bounds memory read, unbounded OOM allocation, or silent corruption past `verify()` or `tokpack decode` is a security bug.

## Reporting a vulnerability

Do not open a public GitHub issue for security vulnerabilities.

1. Use GitHub Private Vulnerability Reporting at `https://github.com/sandy-sachin7/tokpack/security/advisories/new`.
2. Include a minimal reproducer (for example, a small malformed `.tpk` byte sequence or Rust/Python snippet), the affected commit SHA, and the observed behavior.

We aim to acknowledge reports within 72 hours and publish a fix with a regression test as soon as verified.
