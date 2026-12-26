# Contributing to qristal

## Engine changes

- Keep the seven Rust crates free of external crate dependencies. Preserve `no_std` with `alloc` in the trace, HAL and codec crates when default features are disabled.
- Integrate recovery work into the five stages of [`AnytimeScheduler`](crates/qristal-vision/src/scheduler.rs), R0 through R4. Account for the cost of finishing or suspending the work. Keep pending evidence distinct from a completed miss.
- Preserve the Analytic default. For optional fitted observations, document training inputs, parent splits and quantization. Keep acceptance in the shared verifier. See the [policy guide](docs/OBSERVATION_POLICY.md).
- Exercise both positive cases and plausible impostors. Report wrong outputs, extra detections and false positives with denominators. A finite test set only measures what happened on that set.
- Preserve the coordinates, sample order and scores used for a read. Keep replay results separate. See the [recovery contract](docs/RECOVERY_CONTRACT.md).

## Local checks

The minimum Rust version is 1.82. Use stable Rust for formatting and lints, and Python 3.11 or newer for the repository checks. Run from the repository root.

```sh
cargo fmt --all -- --check
cargo fmt --manifest-path bench/Cargo.toml --all -- --check
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo clippy --manifest-path bench/Cargo.toml --all-targets --all-features --locked -- -D warnings
cargo check -p qristal-trace -p qristal-hal -p qristal-codec --no-default-features
cargo test --workspace --release --locked
cargo test --workspace --release --all-features --locked
cargo test --manifest-path bench/Cargo.toml --release --all-features --locked
python3 .github/scripts/check_versions.py
python3 .github/scripts/check_docs.py
python3 -B -m unittest discover -s bench -p 'test_*receipts.py' -v
```

For changes to the Rust engine or wire format, rebuild the committed [WebAssembly module](packages/web/README.md) with its default policy. Check the [Android reader](packages/android/README.md) and [C99 example](crates/qristal-ffi/examples/smoke_c99.c) against the same contract. The [CI workflow](.github/workflows/ci.yml) includes both policies, package checks, no_std builds, training tests and the formal runner.

When reporting performance, compare the same input keys, budgets, policies and execution mode. Include losses as well as gains and separate replay from new camera tests. See [benchmark methods](docs/BENCHMARKS.md). Keep local logs, field data, generated trial archives and machine-specific paths out of the repository. Report sensitive issues [privately](SECURITY.md).

## Maintaining a release

Keep the source version, dependency versions and SDK metadata in sync. The field app has its own version. When updating the published measurement tables, retain the old reports, write new runs to temporary paths and verify the policy of both binaries. Remove exploratory decoded bytes and text before adding the [reports](bench/baselines/) to Git. Recheck the [benchmark summary](docs/BENCHMARKS.md), [integration examples](docs/INTEGRATION.md) and [changelog](CHANGELOG.md). A version tag starts the [publication workflow](.github/workflows/release.yml). A push to main runs CI. After CI passes, tag the tested commit with the exact version, such as `v0.6.0`. Tag builds repeat the checks and package the tested Web and Android SDKs alongside eight native archives. Confirm the version, target commit, asset list and SHA-256 sums on GitHub. Treat registry availability separately. The publication jobs use `CARGO_REGISTRY_TOKEN` and `NPM_TOKEN` when configured. Enable `JSR_PUBLISH` only after linking the JSR package to the repository for OIDC.

## License

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in qristal is dual-licensed under MIT OR Apache-2.0, without additional terms or conditions.
