# sparkpipe-rs

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/awdemos)

Rust core for the sparkpipe LLM serving engine, which targets rings of up to 16x NVIDIA DGX Spark GB10 nodes (sm_121a). This is a fork-in-progress: the orchestration plane moves to Rust, while the CUDA kernels, per-model drivers, and RDMA transport stay in C/CUDA behind a narrow FFI seam.

## What is in the workspace

Eight crates, listed roughly in dependency order:

- `spark-abi` - `#[repr(C)]` bindings for the C application binary interface (ABI), generated with bindgen, plus a layout gate test.
- `spark-sys` - loads model driver shared libraries at runtime (`dlopen`) and validates their ABI before use.
- `spark-core` - arenas, key-value (KV) cache, prefix cache, state pool.
- `spark-sched` - scheduler, work control, stage plan.
- `spark-text` - byte pair encoding (BPE) tokenizer and chat template.
- `spark-model` - model contract parsing with serde.
- `spark-serve` - HTTP gateway, server-sent events (SSE), request lifecycle.
- `spark-node` - rank daemon and backend pump.

## Subsystem status

| Subsystem | Status | Crate |
|---|---|---|
| Stage/driver ABI bindings (`#[repr(C)]`, bindgen, C layout gate) | implemented, Phase 0 | `spark-abi` |
| Model driver loading and ABI validation (port of `spark_driver_loader.c`) | implemented, Phase 0 | `spark-sys` |
| Model contract parsing (serde, replaces `runtime/json.c` usage) | implemented, Phase 0 | `spark-model` |
| Arenas, KV cache, prefix cache, state pool | planned, Phase 1 | `spark-core` |
| Scheduler, work control, stage plan | planned, Phase 2 | `spark-sched` |
| BPE tokenizer, chat template | planned, Phase 3 | `spark-text` |
| HTTP gateway, SSE, request lifecycle | planned, Phase 3 | `spark-serve` |
| Rank daemon, backend pump | planned, Phase 4 | `spark-node` |
| CUDA kernels (`inference/kernels/*.cuh`), per-model drivers, RDMA transport | stays in C | linked via `spark-sys` |

## Design rules

- `unsafe` is confined to `spark-abi` and `spark-sys`. The other crates work with safe wrapper types.
- The C tree is read-only. `SPARKPIPE_C_ROOT` (default `../sparkpipe`) points at it, and bindgen and the layout probe read its headers while tests compile fixtures against them. Nothing in this workspace writes to it. A copy of the headers this crate builds against is also vendored under `crates/spark-abi/vendor/sparkpipe`, including the model family directories `dsv4`, `glm52`, `k3`, `mimo25`, and `qwen36`.
- Fail-closed gates, mirroring the C tree: the `spark-abi` layout gate compiles and runs a C probe that asserts `sizeof` and `_Alignof` parity for every ABI struct, so a mismatch between the Rust bindings and the C headers fails the build instead of corrupting memory at runtime. Driver loading runs the same validation the C loader runs.
- GPU-free CI is a first-class mode, following the C tree's cuda_stub philosophy.

## Prerequisites

- Rust 1.85 or newer (the workspace pins `rust-version = "1.85"`, edition 2021).
- A C compiler, used by the layout probe and by the C parts of the build.
- libclang, which bindgen needs to parse the C headers.

## Build and test

```sh
# one-time: libclang for bindgen (a PyPI wheel works fine)
uv venv ../sparkpipe-rs-tools/.venv && uv pip install --python ../sparkpipe-rs-tools/.venv/bin/python libclang

cargo build --workspace
cargo test --workspace
```

Environment variables:

- `SPARKPIPE_C_ROOT` - location of the C tree.
- `LIBCLANG_PATH` - override libclang discovery.
- `CC` - compiler used by the layout probe.

## Reference model

Kimi K2.7 Code (`moonshotai/Kimi-K2.7-Code`): 1T parameter mixture-of-experts with 32B active, 61 layers, MLA, 384 experts with top-8 routing, 256K context. The contract is to be authored in Phase 5; weights come from HuggingFace, so check disk space first (roughly 0.5 to 1 TB for the checkpoint).

## Documentation

`docs/PORT_LEDGER.md` is the running record of what moved, what stayed, and deliberate behavior changes.

## License

Licensed under either of MIT or Apache-2.0, at your option, as declared in `Cargo.toml`.
