## Summary

Explain what this pull request changes and why.

## Verification

Paste the commands you ran and their pass counts:

- [ ] `cargo fmt --check`
- [ ] `cargo test --workspace`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `maturin develop --release && pytest tests/python/test_tokpack.py -v`

## Benchmarks (if performance or compression changed)

Paste the before and after table from `benchmarks/bench_layer1.py` on real FineWeb tokens (`--download-fineweb-mb 64` or `--input`), plus your CPU model.
