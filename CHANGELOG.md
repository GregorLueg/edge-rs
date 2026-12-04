# Changelog

## v0.5.0

### Breaking changes

* `CompressedSparse::indptr` and `from_parts` take `Vec<u64>`, so matrices
  with more than `u32::MAX` stored values fit. `indices` stay `u32`. Results
  are identical at the same seed.

## v0.4.0

### Features

* NEBULA is much faster on wide designs (many covariates or factor levels).
  Results agree with the previous release to rounding at the same seed.
* `voom`, `voom_lmfit`, `glm_ql_fit`, `glm_fit`, `estimate_disp` and RLE /
  upper-quartile normalisation are faster. Results are identical at the same
  seed.

### Changes

* NEBULA stage one now stops on nebula's own absolute tolerance (`1e-6`)
  rather than a far tighter relative one. Results move slightly at the same
  seed, within the parity tolerances against R.
* Internal cleanup: duplicated solvers and helpers merged, documentation
  trimmed. No API change; results are identical at the same seed.
* A bad library size in `calc_norm_factors` now reports the shared "library
  sizes must be positive and finite" error instead of naming the sample.

### Notes

* Python bindings for the bulk edgeR QL and limma-voom stacks live in
  `python/` and ship to PyPI as `edge-rs`, with their own
  [changelog](python/CHANGELOG.md). The crate excludes `python/` from its
  package, so nothing changes for Rust users.

## v0.3.3

### Fixes

* NEBULA-LN stage one now restarts when it ends on the lower bound of the
  subject variance and keeps the better fit. Affected genes get an interior
  `sigma^2` and larger, correct SEs; all other genes are unchanged at the same
  seed.

## v0.3.2

### Fixes

* `ebayes` could hang on large fits with homogeneous noise. The culprit was
  statrs' `inv_beta_reg`, used as the start for the t quantile in `tmixture`:
  its loops are unbounded and spin forever on tiny tail probabilities. It's
  gone; the inverse now starts from the small-`x` asymptote and works in
  `ln x`. That also fixes `t_isf_log` returning `inf` on one df at
  `log_p = -700` and losing digits on huge df (7e-5 off at df 1e9). Against R's
  `qt` it's now within 1e-8 for df up to 1e9 and `log_p` down to -700.

### Features

* `lm_fit` fits all genes with two GEMMs when nothing is missing, weights are
  absent or shared across genes, and there's no block correlation. This is
  limma's own `lm.series` shortcut. 10k samples by 19k genes, 60 coefficients:
  52 s down to 0.33 s, against 16 s for R's `lmFit`. Results match the per-gene
  path to 2e-14.

## v0.3.1

### Notes

* faer is built without its default features, which drops the `npy` chain
  (npyz, py_literal, pest_derive, stacker). The stacker build script failed on
  Windows ARM64. Downstream crates must also declare faer with
  `default-features = false`, as cargo unifies features.

## v0.3.0

### Breaking changes

* The `gpu` feature moves to cubecl 0.11 and cubecl-utils-rs 0.2. Callers need
  the same versions.
* The GPU API drops its runtime generic, following cubecl. `nebula_sparse_gpu`,
  `opt_pml_batch`, `solve_per_gene`, `ResidentBatch` and `launch_opt_pml` take
  a `&Client` instead of a `&ComputeClient<R>`, and `PmlGpuTensors` holds
  `GpuTensor<F>`. Build the client with
  `<WgpuRuntime>::client(&WgpuDevice::default())`, with `Runtime` from
  `cubecl_utils_rs::prelude`.
* faer 0.24.

### Notes

* On cubecl 0.11 the GPU path is up to 13% faster at 20000 cells and 13%
  slower on repeated solves at 80000 cells (M1 Max, 3 coefficients). GPU
  against CPU accuracy is unchanged.
* `benches/bulk_bench.rs` times the bulk limma and edgeR entry points.

## v0.2.1

### Features

* NEBULA is several times faster. Against R nebula 1.5.8 on 100 genes of 20000
  cells, one thread against one core: NEBULA-LN 0.78 s against 1.94 s and
  NEBULA-HL 5.4 s against 6.7 s with a continuous cell-level covariate, and
  0.74 s against 1.92 s and 1.8 s against 6.9 s with a categorical one. On ten
  threads the four take 0.11 to 0.71 s.
  * Stage two searches the two variance components with BOBYQA, ported from
    NLopt 2.7.1 as `nloptr::bobyqa` runs it, so it makes about forty fits
    per gene where the simplex and polish made 120. It retraces nloptr point
    for point on six bounded problems.
  * Stage one takes projected Newton steps on a fused Hessian on dense designs,
    falling back to L-BFGS-B.
  * The penalised fit sweeps every cell once per Newton step instead of a dozen
    times.
  * Designs whose cell-level columns are categorical sum each gene's zero
    counts from per-run tables, one lookup per subject and cell type, so a gene
    costs its positive counts rather than every cell.
* `nebula_sparse_gpu` runs 1.9x to 3.3x faster than the ten-thread CPU path
  (500 genes, 20000 to 100000 cells), up to 2.8x faster on the device at eight
  coefficients. A design with zero-count tables runs the CPU path from it,
  which is faster there and accepts designs wider than eight columns.

### Bug fixes

* The one-component NEBULA-LN refit no longer stops on a variance bound its
  simplex collapsed onto; it restarts once from between the bound and the
  start. This settles the `sc_high` gene the tests recorded as an open gap.

### Notes

* Results move against v0.2.0 within nebula's own reproducibility: stage two
  now takes R's optimiser path, and the `1e-6` jitter of the profile likelihood
  sends nearby runs to slightly different points. The R fixtures gate every
  change; three new categorical fixtures cover the zero-count tables.
* Repo clean-up: reduction in documentation and unnecessary details.

## v0.2.0

### Breaking changes

* `NebulaParams` gains a public `min_subjects` field. Code building the struct
  with an exhaustive literal no longer compiles; `..NebulaParams::default()`
  keeps working.

### Features

* NEBULA can drop genes that too few subjects express. `min_subjects` counts
  the subjects whose own mean count per cell clears `cpc` and drops the gene
  below the threshold. `cpc` and `mincp` pool every cell, so a single subject
  could carry a gene through and leave a subject-level coefficient resting on a
  handful of subjects. Applies to `nebula`, `nebula_sparse` and
  `nebula_sparse_gpu`. Defaults to `0`, off, which matches the R package.

## v0.1.2

### Features

* Expose the `scran_lowess()` function, a modified version of Limma's Lowess
  designed for HVG detection in single cell.

## v0.1.1

### Bug fixes

* The GPU NEBULA kernel no longer demands a 32-lane plane. It reads the plane
  width at run time, so it runs on AMD, Intel and software adapters such as
  lavapipe instead of refusing them. Checked on Metal (32 lanes) and lavapipe
  (4 lanes); no measurable change on an M1 Max.

## v0.1.0

* GPU-accelerated NEBULA added via the wgpu/cubecl framework, behind the `gpu`
  feature. `nebula_sparse_gpu` takes and returns what `nebula_sparse` does, runs
  stage two's fits on the device in `f32` and finishes each in `f64` on the
  host. 3.4x to 7.5x over the CPU path under NEBULA-HL on an M1 Max.
* `gpu-tests` feature and a GPU lane in CI.

## v0.0.5

* `AplWorkspace` added: the adjusted profile likelihood point by point, with the
  coefficients carried from one dispersion to the next. Callers running their
  own search over the dispersion, rather than a grid, no longer pay a cold
  restart per evaluation the way repeated `apl_at` calls do. `apl_grid` now runs
  on top of it.

## v0.0.4

* `remove_batch_effect` added.

## v0.0.3

* Ported in eBayes, contrasts.fit, MArrayLm to also enable the limma-voom
  workflow fully in Rust. E2E parity tests again fixtures generated via R.

## v0.0.2

* Public entry point to directly take `CompressedSparse` data.
* `QlFit::as_glm_fit()` and `QlFit::ql_summary()` accessors added.

## v0.0.1

* Pre-release version that should have most of the functionality ported from
  edgeR, edgePython and NEBULA, minus the visualisations and pathway enrichment
  tools.
