# Agent instructions

Read by Claude Code (via `CLAUDE.md`), Codex and other agents that honour
`AGENTS.md`. Humans are welcome too. One maintainer, Gregor, works on this
repo, and he often runs several agent sessions on it in parallel, so assume
another session may be changing things.

## What this is

`edge-rs` is a from-scratch Rust port of the edgeR numerical stack (normalisation,
Cox-Reid dispersion estimation, the Levenberg-damped NB GLM, quasi-likelihood
weights, the exact test, `diffSpliceDGE`), the parts of limma edgeR leans on
(`squeezeVar`, `fitFDist`, lowess/locfit smoothing, `voomLmFit`), and NEBULA
(negative binomial gamma mixed models for single cell). No R or Python runtime is
involved; the crate is pure Rust. The default build is CPU-only; the `gpu`
feature adds a CubeCL/wgpu NEBULA path in `src/gpu/` (`gpu-tests` for the
tests that need a wgpu adapter).

## Commands

```sh
cargo build --release
cargo test --release                       # parity tests are slow in debug
cargo test --release --test e2e_bulk_ql    # one E2E binary
cargo test --release glm::levenberg        # unit tests matching a path
cargo clippy --all-targets -- -D warnings
cargo doc --no-deps --open
```

`#![warn(missing_docs)]` is on at the crate root, so every public item needs a doc
comment or the build warns.

AVX-512 kernels are compile-time gated on `target_feature = "avx512f"`. `wide`'s
512-bit types only appear with `RUSTFLAGS="-C target-cpu=x86-64-v4"`; a bare
`+avx512f` is not enough. Without it, x86 tops out at AVX2 and aarch64 at NEON.
The runtime probe in `detect_simd_level` handles dispatch below that.

## Parity testing

The E2E suites in `tests/e2e_*.rs` gate against committed CSV fixtures under
`tests/data/e2e`, written by `tests/r/generate_fixtures.R` against edgeR 4.10.7,
limma 3.68.5, statmod 1.5.2 and nebula 1.5.9. CI never runs the R. Regenerate by
hand from the repository root after an upstream bump and inspect the diff:

```sh
Rscript tests/r/generate_fixtures.R
```

Input matrices are written once and read back forever, so a fixture diff always
means an expected value moved, never that the data was redrawn.

**Tolerances are measured, not guessed.** `tests/common/mod.rs` prints the worst
observed error per labelled quantity when `EDGE_RS_TOL_REPORT` is set, even on a
pass:

```sh
EDGE_RS_TOL_REPORT=1 cargo test --release --test 'e2e_*' -- --nocapture
```

Read a tolerance off the NEEDS column of that table, not off the worst relative
error, and record the measured worst case in the doc comment on the constant.
`src/sc/nebula.rs` is the pattern to follow.

## Upstream policy

The port's working reference is [`edgePython`](https://github.com/pachterlab/edgePython),
but **edgeR, limma and nebula win wherever the Python disagrees with them**.
Those are what users compare against. The rare exception is where edgeR or limma
are themselves wrong, verified by reproducing the fault in the installed package;
reproducing a bug faithfully is not parity worth having.

Every such divergence is recorded in `docs/UPSTREAM_DEVIATIONS.md` (Section A:
edgePython is wrong; Section B: edgeR/limma are wrong), each with the upstream
file and line, the ported location, and a test that would fail if the behaviour
drifted back. **Any new deliberate deviation belongs there.** NEBULA is ported
from the `nebula` package's own C++, not from edgePython, whose standard errors
are 6 to 89 per cent off.

The edgePython entries were read against version 0.5.1, commit `4be67c8`, and the
doc says so. A file-and-line citation with no commit behind it rots the moment
upstream edits the file. Re-pin the header if you check the claims against a
newer checkout.

## Architecture

Layered bottom-up; `src/lib.rs` carries the crate-level policy in its header.

- `utils/`: `EdgeFloat` (blanket-implemented bound over `f32`/`f64`),
  `EdgeSimd`, `Recycled`, `CompressedSparse`, design-matrix helpers.
- `numeric/`: everything edgePython reaches into `scipy` for. Special
  functions, distribution tails, L-BFGS-B, Nelder-Mead, interpolation.
- `core/`: `DgeList`, `filterByExpr`, `cpm`/`aveLogCPM`, TMM and friends.
- `glm/`, `dispersion/`, `ql/`, `exact/`: the edgeR stack proper.
- `limma/`: only what `estimateDisp`, `glmQLFit` and `voomLmFit` actually reach
  for, plus `removeBatchEffect`. Not a general limma port.
- `sc/`: NEBULA. Driver (`nebula.rs`), kernels (`ptmg.rs`, `pml.rs`), Wald
  tests, dispersion shrinkage.
- `splicing.rs`, `results.rs` (`topTags`, `decideTests`), `errors.rs`.

### Numeric policy

Public containers and fits are generic over `EdgeFloat`, so single-cell counts
can be held as `f32` and halve the memory. **Likelihood evaluation, Cox-Reid
log-determinants, the optimisers and every p-value run in `f64` regardless of
`T`.** An NB deviance is a difference of large logs and loses edgeR parity in
`f32` long before it saves anything. Everything derived from counts (library
sizes, offsets, dispersions, weights) is `f64`.

### Layout and parallelism

Counts are dense and **gene-major**: `n_genes` rows of `n_samples`, row-major, so
one gene is a contiguous slice. Genes are the parallel axis almost everywhere:
rayon over genes with a per-thread scratch buffer, rather than the batched matrix
operations edgePython needs to go fast in NumPy.

Two documented exceptions: normalisation parallelises over samples (TMM's unit of
work is one sample against a reference column) and transposes once on entry;
`splicing.rs` uses both axes. Any module departing from the rule says so in its
own header.

The single-cell path does not go through `DgeList` at all. NEBULA takes per-gene
slices directly, which is what keeps the crate free of any particular sparse
container. `CompressedSparse::transpose` is free (a label flip); `convert` moves
data.

### Conventions

- `use crate::prelude::*;` over deep imports in new code.
- One `thiserror` enum, `EdgeErrors`, grouped by subsystem with section comments.
  Add variants to the matching section, not the bottom. Anything a caller could
  plausibly hit returns `Err`; panics are for broken invariants only.
- Unit tests live inline at the bottom of their module; E2E goes in `tests/*.rs`.
- SIMD width lives in `src/utils/simd.rs` and nowhere else. No `wide` types or
  intrinsics outside that file.
- `Recycled<T>` is edgeR's `compressedMatrix`: use it for anything logically
  `n_genes × n_samples` that varies along only one axis.
- Section banners (`//////////`) separate consts, types and impls within a file.

## Python package

`python/` is its own cargo workspace root, so a root `cargo` command never compiles pyo3.

- `python/src/`: the PyO3 crate `edge-rs-py`, lib `_edge_rs`.
- `python/edge_rs/`: the Python package. `DgeList` in `_dgelist.py`, the edgeR and limma entry points in `_edger.py` and `_limma.py`, `_pipelines.py`, the AnnData layer in `_anndata.py`, input validation in `_validate.py`, `_edge_rs.pyi` stubs.
- `python/tests/`: pytest suite. `python/docs/` is the mkdocs site, `python/docs/vignettes/` holds jupytext `.py` sources with generated `.ipynb` twins, built by `python/dev/vignettes.py` (`execute` or `check`).
- Versioned independently of the core crate. Changelog in `python/CHANGELOG.md`.
- The default feature is `gpu` (the wgpu NEBULA path). CI also runs a `--no-default-features` lane.
- Python 3.11 or newer. Runtime dependencies are numpy, beartype and polars; `anndata` and `formulaic` are the optional `anndata` extra.

```sh
cd python
uv sync                                    # environment, dev group included
uv run maturin develop --release           # build the extension into the venv
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
```

## Style guides

Read the matching guide before writing or reviewing code:

- Rust: [.claude/skills/rust-style/SKILL.md](.claude/skills/rust-style/SKILL.md)
- Python: [.claude/skills/python-style/SKILL.md](.claude/skills/python-style/SKILL.md)

Heavy work goes to Rust. Python validates inputs, calls into Rust and hands back numpy arrays or polars frames. No numerics in Python.

## How to write code here

### Decision ladder

Before writing anything, walk down this list and stop at the first yes:

1. Does this need to exist? No: skip it (YAGNI).
2. Does the stdlib do it? Use it.
3. Does a native platform feature do it? Use it.
4. Does an installed dependency (or the upstream crates `cubecl-utils-rs`) do it? Use it.
5. Is it one line? Write one line.
6. Only then: the minimum that works.

### Rules

- KISS. No needless abstraction, no helpers that wrap one call, no being clever for its own sake.
- No Java. No trait or class hierarchies for their own sake, no `*Manager`, `*Factory`, `*Service`, no builder for a struct with three fields. Plain functions and flat data first; a trait earns its place when there are two real implementations.
- Write only the code the task asks for. No speculative options, scaffolding or tests nobody asked for. Doc comments are not optional, see the style guides.
- Validate inputs once, at the boundary. Do not check the same thing in both Python and Rust.
- Comments are rare: gotchas, invariants, non-obvious decisions. Never narrate the code, never leave tombstones for removed code. Delete dead code outright.
- If a docstring and the function body disagree, the body wins: fix the docstring.
- Do not guess APIs or signatures. Read the source, including the upstream crates `cubecl-utils-rs` in `~/.cargo/registry`, or ask. If a file is truncated or the task is unclear, ask.
- `pub` Rust items and public Python names may be used by other packages (the Python package and others). Ask before removing them.
- Do not touch `README.md`, `CHANGELOG.md` or `NEWS.md` unless asked. If a change alters behaviour, API or performance, say which docs are now out of date.
- Measure before claiming. Nothing is faster, fixed or working until a number or a passing test says so. Do not name a bottleneck before the stages are timed. Reference values from R or Python come from running them, never from memory.
- British English everywhere: `normalise`, `behaviour`, `serialise`.
- No emojis. No em dashes as punctuation.

## Working together

- One branch (or worktree) per task. Never push to `main`, never merge, never publish or bump versions unless asked. Gregor reviews and merges.
- Commit once the change builds and its tests pass. One-line messages, no body: `feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`, `test: ...`, `bench: ...`.
- Before planning, before each commit and before handing back, check `main` for drift (`git log --oneline HEAD..main`) and rebase if it moved. On conflicts, stop and ask.
- Benchmarks only count on a quiet machine. Announce a timing run to the other sessions on the machine, run nothing heavy during someone else's run, and mark numbers from an overlapping run as suspect.
