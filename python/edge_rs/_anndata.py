"""NEBULA on `AnnData`, returning a pandas frame.

The counts are read straight out of the layer's CSR buffers: the Rust side
transposes them one gene block at a time, so peak memory is the matrix plus
one block. Scanpy itself is never imported.

Imported on first access of ``edge_rs.nebula``, so `anndata` stays an optional
dependency.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import polars as pl
from anndata import AnnData
from beartype import beartype
from formulaic import Formula, model_matrix
from formulaic.formula import SimpleFormula
from scipy import sparse

from edge_rs import _edge_rs
from edge_rs._limma import make_contrasts
from edge_rs._validate import CONF, tested

###########
# Globals #
###########

# Per-gene fit diagnostics, contrast independent, in output order.
GENE_COLUMNS: tuple[str, ...] = (
    "subject_overdispersion",
    "cell_overdispersion",
    "cell_overdispersion_shrunk",
    "convergence",
    "sigma_at_bound",
)


#########
# Types #
#########


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class NebulaFit:
    """A NEBULA fit for every gene that passed the expression filter.

    The fit does not depend on what is tested, so `test` takes any number of
    coefficients or contrasts without refitting.

    Attributes:
        coef_names: Design column names, empty for a NumPy design.
        coefficients: `(n_genes, n_coef)` fixed effects, natural log scale,
            indexed by gene name.
        covariance: `(n_genes, n_coef (n_coef + 1) / 2)` covariance of the
            fixed effects per gene, packed upper triangular and column-major:
            `(i, j)` with `i <= j` at `j (j + 1) / 2 + i`.
        genes: Per-gene diagnostics indexed by gene name:
            ``subject_overdispersion`` (sigma^2), ``cell_overdispersion``
            (phi^-1), ``cell_overdispersion_shrunk`` when shrinking,
            ``convergence`` (at or below -20 is a likely failure) and
            ``sigma_at_bound``.
    """

    coef_names: list[str]
    coefficients: pd.DataFrame
    covariance: np.ndarray
    genes: pd.DataFrame

    def test(
        self,
        *,
        coef: int | str | None = None,
        contrast: str | np.ndarray | Sequence[float] | pl.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Wald test of one coefficient or contrast per gene.

        Args:
            coef: A 0-based design column or its name, e.g.
                ``"condition[T.treated]"``. `None` with no `contrast` takes the
                last column.
            contrast: One weight per design column, a one-column frame from
                `make_contrasts`, or an expression over `coef_names` such as
                ``"cell[T.b] - cell[T.c]"``. Exclusive with `coef`.

        Returns:
            One row per gene: ``log_fc`` (natural log), ``se``, ``z``,
            ``p_value``, ``fdr``, then the columns of `genes`.

        Raises:
            ValueError: On both `coef` and `contrast`, an unknown name, or a
                contrast that is not a single column of one weight per
                coefficient.
        """
        n_coef = self.coefficients.shape[1]
        if isinstance(contrast, str):
            contrast = make_contrasts([contrast], self.coef_names)
        pos, weights = tested(self.coef_names, n_coef, coef, contrast)
        if weights is None:
            assert pos is not None
            weights = np.zeros((n_coef, 1))
            weights[pos[0], 0] = 1.0
        if weights.shape[1] != 1 or not np.isfinite(weights).all():
            raise ValueError(
                "Test one finite contrast at a time; call `test` once per contrast."
            )
        res = _edge_rs.nebula_wald(
            np.ascontiguousarray(self.coefficients.to_numpy()),
            self.covariance,
            weights[:, 0].tolist(),
        )
        out = pd.DataFrame(res, index=self.coefficients.index)
        return pd.concat([out, self.genes], axis=1)


###########
# Helpers #
###########


@beartype(conf=CONF)
def _counts(adata: AnnData, layer: str | None) -> tuple[sparse.csr_matrix, pd.Index]:
    """The count matrix as a canonical CSR, and its gene names.

    A layer of that name wins over ``"raw"``, which otherwise means
    ``adata.raw.X``. CSR with `float32` or `float64` data passes through
    uncopied; anything else costs one conversion.

    Raises:
        ValueError: If the layer does not exist.
        TypeError: If the matrix is neither sparse nor a NumPy array.
    """
    match layer:
        case None:
            x, var_names = adata.X, adata.var_names
        case str() if layer in adata.layers:
            x, var_names = adata.layers[layer], adata.var_names
        case "raw" if adata.raw is not None:
            x, var_names = adata.raw.X, adata.raw.var_names
        case _:
            raise ValueError(
                f"No layers[{layer!r}]. Layers are {list(adata.layers)}; "
                "`layer=None` reads X, `layer='raw'` reads adata.raw.X."
            )
    if not isinstance(x, np.ndarray | sparse.spmatrix | sparse.sparray):
        raise TypeError(
            f"The counts are a {type(x).__name__}; load them into memory as a "
            "scipy sparse matrix or a NumPy array."
        )
    # Shares the buffers of a CSR matrix or array; converts anything else.
    csr = sparse.csr_matrix(x)
    if not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
    if csr.dtype not in (np.float32, np.float64):
        csr = sparse.csr_matrix(
            (csr.data.astype(np.float32), csr.indices, csr.indptr), shape=csr.shape
        )
    return csr, var_names


@beartype(conf=CONF)
def _formula(design: str) -> SimpleFormula:
    """A one-sided Formulaic formula.

    Raises:
        ValueError: On a formula with a left-hand side or several parts.
    """
    # FormulaMeta dispatches to a concrete subclass; ty only sees the ABC.
    formula = Formula(design)  # ty: ignore[abstract-class-instantiation]
    if not isinstance(formula, SimpleFormula):
        raise ValueError(f"The design must be a one-sided formula, got {design!r}.")
    return formula


@beartype(conf=CONF)
def _model_matrix(
    obs: pd.DataFrame, formula: SimpleFormula
) -> tuple[np.ndarray, list[str]]:
    """The Formulaic design over complete cells, and its column names.

    Unused categories are dropped first, so a level that lost all its cells to
    the missing-value filter does not leave an all-zero column.

    Raises:
        ValueError: If a transform yields a non-finite value.
    """
    obs = obs.apply(
        lambda s: (
            s.cat.remove_unused_categories()
            if isinstance(s.dtype, pd.CategoricalDtype)
            else s
        )
    )
    mm = model_matrix(formula, obs, na_action="raise")
    names = [str(c) for c in mm.columns]
    mm = np.ascontiguousarray(mm.to_numpy(dtype=np.float64))
    if not np.isfinite(mm).all():
        bad = [
            n
            for n, ok in zip(names, np.isfinite(mm).all(axis=0), strict=True)
            if not ok
        ]
        raise ValueError(f"The design columns {bad} hold non-finite values.")
    return mm, names


@beartype(conf=CONF)
def _check_rank(mm: np.ndarray, names: list[str]) -> None:
    """Rejects a design that is not of full column rank.

    Raises:
        ValueError: If the columns are linearly dependent. nebula only warns
            and the fit then reports zero standard errors.
    """
    if np.linalg.matrix_rank(mm) < mm.shape[1]:
        names = names or [str(j) for j in range(mm.shape[1])]
        # Name each column that adds nothing to the ones before it.
        dependent = [
            names[j]
            for j in range(1, mm.shape[1])
            if np.linalg.matrix_rank(mm[:, : j + 1]) == np.linalg.matrix_rank(mm[:, :j])
        ]
        raise ValueError(
            f"The design is not of full rank: {dependent} are constant or "
            f"linear combinations of the columns before them in {names}."
        )


@beartype(conf=CONF)
def _obs_mask(
    mask_obs: str | np.ndarray | pd.Series | None, obs: pd.DataFrame
) -> np.ndarray:
    """The cells to fit as a boolean array over obs, all when `None`.

    Raises:
        ValueError: On an unknown column, a non-boolean or incomplete mask, or
            one of the wrong length.
    """
    match mask_obs:
        case None:
            return np.ones(obs.shape[0], dtype=bool)
        case str():
            if mask_obs not in obs.columns:
                raise ValueError(f"obs has no column {mask_obs!r} for `mask_obs`.")
            mask = obs[mask_obs]
        case pd.Series():
            # Aligned by label; an unmatched cell is NaN and rejected below.
            mask = mask_obs.reindex(obs.index)
        case _:
            mask = pd.Series(mask_obs.ravel()) if mask_obs.ndim == 1 else None
    if (
        mask is None
        or len(mask) != obs.shape[0]
        or not pd.api.types.is_bool_dtype(mask)
        or mask.isna().any()
    ):
        raise ValueError(
            f"`mask_obs` needs {obs.shape[0]} booleans, one per obs; a Series is "
            "matched to obs_names by its index."
        )
    return mask.to_numpy(dtype=bool)


@beartype(conf=CONF)
def _gene_indices(
    genes: Sequence[str] | np.ndarray | pd.Index | None, var_names: pd.Index
) -> np.ndarray:
    """0-based `uint32` genes from names or a boolean mask, all when `None`.

    Raises:
        ValueError: On an unknown or repeated name, or a mask of the wrong length.
    """
    if genes is None:
        return np.arange(len(var_names), dtype=np.uint32)
    if isinstance(genes, np.ndarray) and genes.dtype == bool:
        if genes.shape != (len(var_names),):
            raise ValueError(f"The gene mask needs {len(var_names)} entries.")
        return np.flatnonzero(genes).astype(np.uint32)
    idx = var_names.get_indexer(list(genes))
    if (idx < 0).any():
        missing = [g for g, i in zip(genes, idx, strict=True) if i < 0][:5]
        raise ValueError(f"Genes not in var_names, e.g. {missing}.")
    if np.unique(idx).size != idx.size:
        raise ValueError("`genes` lists a gene twice.")
    return idx.astype(np.uint32)


###############
# Entry point #
###############


@beartype(conf=CONF)
def nebula(
    adata: AnnData,
    subject_key: str,
    design: str | np.ndarray | pd.DataFrame,
    *,
    layer: str | None = "counts",
    genes: Sequence[str] | np.ndarray | pd.Index | None = None,
    mask_obs: str | np.ndarray | pd.Series | None = None,
    offset: np.ndarray | pd.Series | Sequence[float] | None = None,
    method: Literal["ln", "hl"] = "ln",
    cpc: float = 0.005,
    mincp: int = 5,
    min_subjects: int = 0,
    shrink_dispersion: bool = True,
    gene_block_size: int = 1000,
    device: Literal["cpu", "gpu"] = "cpu",
) -> NebulaFit:
    """NEBULA's negative binomial gamma mixed model, per gene.

    The variance splits into a subject-level random effect and a cell-level
    overdispersion, so donors are modelled rather than pseudoreplicated. A fit
    takes milliseconds to seconds per gene, so pass the HVGs or a candidate set
    as `genes` rather than all of them. Cells need not be sorted by subject.

    Args:
        adata: Annotated data matrix with raw counts.
        subject_key: obs column with the subject (donor), the random effect.
        design: A Formulaic formula over obs, e.g.
            ``"~ condition * age"``, or a precomputed design with one row per
            obs. A DataFrame is matched to `obs_names` by its index and its
            columns name the coefficients; an array goes by position and its
            coefficients by number. Formulaic treatment codes against the
            first level (category order, else sorted) and names the columns
            ``condition[T.treated]``.
        layer: Where the counts are. ``None`` reads ``X``, ``"raw"`` reads
            ``adata.raw.X`` unless a layer of that name exists.
        genes: Gene names or a boolean mask over var. `None` fits every gene.
        mask_obs: Fit only these cells, e.g. one cell type, without
            subsetting the AnnData. A boolean array over obs, a boolean Series
            matched to `obs_names` by its index, or the name of a boolean obs
            column. `None` fits every cell. The default offset is still each
            cell's library size over every gene.
        offset: Strictly positive scaling per cell, one per obs. A Series is
            matched to `obs_names` by its index, anything else by position.
            `None` uses the library size over every gene of the layer.
        method: ``"ln"`` for NEBULA-LN, ``"hl"`` for NEBULA-HL. LN falls back
            to HL below 30 cells per subject, as in R.
        cpc: Drop a gene whose mean count per cell is at most this.
        mincp: Drop a gene expressed in fewer cells than this.
        min_subjects: Drop a gene fewer subjects than this express. ``0`` is off.
        shrink_dispersion: Also shrink the cell-level overdispersions towards
            an empirical Bayes prior. Does not change the test.
        gene_block_size: Genes transposed and fitted at a time. Bounds the
            memory on top of the counts.
        device: ``"gpu"`` runs the penalised fits on the wgpu device (Metal,
            Vulkan or DX12) in `float32`, so results land close to the CPU
            path but not on it. A design of categoricals only runs the CPU
            path anyway, which is faster there. Check
            `edge_rs.gpu_available()` first.

    Returns:
        The `NebulaFit` over the genes that passed the expression filter, in
        input order. Its `test` runs the Wald test.

    Raises:
        ValueError: On a missing layer or column, non-integral counts, a
            two-sided formula, a design of the wrong shape or not of full
            rank, a bad offset, or no gene passing the filter.
        RuntimeError: With ``device="gpu"`` and no usable GPU.

    References:
        He et al., Communications Biology 4, 629, 2021.

    Examples:
        >>> fit = edge_rs.nebula(adata, "donor", "~ condition + age", genes=hvgs)
        >>> fit.test(coef="condition[T.treated]").sort_values("p_value").head()
        >>> fit.test(coef="age")
    """
    if device == "gpu" and not _edge_rs.gpu_available():
        raise RuntimeError(
            "No usable GPU: this build lacks the GPU path or wgpu finds no "
            "adapter (Metal, Vulkan or DX12). Use device='cpu'."
        )
    x, var_names = _counts(adata, layer)
    formula, full, names, terms = None, None, [], []
    match design:
        case str():
            formula = _formula(design)
            terms = sorted(formula.required_variables)
        case pd.DataFrame():
            # Aligned by label, as an offset Series is; unmatched cells are NaN.
            names = [str(c) for c in design.columns]
            full = design.reindex(adata.obs_names).to_numpy(dtype=np.float64)
        case _:
            full = np.asarray(design, dtype=np.float64)
    if full is not None and (full.ndim != 2 or full.shape[0] != adata.n_obs):
        raise ValueError(
            f"A design matrix needs one row per obs ({adata.n_obs}), got shape "
            f"{full.shape}."
        )
    needed = list(dict.fromkeys([*terms, subject_key]))
    obs_all = adata.obs
    if not isinstance(obs_all, pd.DataFrame):
        raise TypeError("obs is not a pandas DataFrame; load the AnnData into memory.")
    missing = [c for c in needed if c not in obs_all.columns]
    if missing:
        raise ValueError(f"obs has no column(s) {missing}.")

    keep = _obs_mask(mask_obs, obs_all)
    complete = obs_all[needed].notna().all(axis=1).to_numpy()
    if full is not None:
        # Not `&=`: under copy-on-write, `to_numpy` can hand back a read-only view.
        complete = complete & np.isfinite(full).all(axis=1)
    if not complete[keep].all():
        warnings.warn(
            f"Dropping {int((~complete[keep]).sum())} cell(s) with a missing "
            "design or subject value.",
            stacklevel=2,
        )
    cells = np.flatnonzero(complete & keep)
    if cells.size == 0:
        raise ValueError(
            "No cells left after `mask_obs` and dropping missing design or "
            "subject values."
        )

    subject_codes, subjects = pd.factorize(obs_all[subject_key].iloc[cells])
    if len(subjects) < 2:
        warnings.warn(
            "Only one subject found. The subject-level variance has nothing to "
            "estimate from and NEBULA collapses to a plain negative binomial.",
            stacklevel=2,
        )
    # Cells grouped by subject, the order the Rust side reads the subjects in.
    order = np.argsort(subject_codes, kind="stable")
    cells = cells[order]
    if formula is not None:
        mm, names = _model_matrix(obs_all.iloc[cells][terms], formula)
    else:
        assert full is not None
        mm = np.ascontiguousarray(full[cells])
    _check_rank(mm, names)

    off = None
    if offset is not None:
        if isinstance(offset, pd.Series):
            # Aligned by label, not position; unmatched cells become NaN below.
            offset = offset.reindex(adata.obs_names)
        off = np.asarray(offset, dtype=np.float64).ravel()
        if off.shape != (adata.n_obs,) or not (np.isfinite(off) & (off > 0)).all():
            raise ValueError(
                f"`offset` needs {adata.n_obs} finite, strictly positive values; "
                "a Series is matched to obs_names by its index."
            )
        off = np.ascontiguousarray(off[cells])

    res = _edge_rs.nebula_cell_major(
        x.data,
        x.indices,
        x.indptr.astype(x.indices.dtype, copy=False),
        x.shape[1],
        cells.astype(np.uint32),
        subject_codes[order].astype(np.uint32),
        _gene_indices(genes, var_names),
        mm,
        offset=off,
        method=method,
        cpc=cpc,
        mincp=mincp,
        min_subjects=min_subjects,
        shrink_dispersion=shrink_dispersion,
        gene_block_size=gene_block_size,
        device=device,
    )
    index = var_names[res["gene_idx"]]
    return NebulaFit(
        coef_names=names,
        coefficients=pd.DataFrame(
            res["coefficients"], index=index, columns=names or None
        ),
        covariance=res["covariance"],
        genes=pd.DataFrame(
            {c: res[c] for c in GENE_COLUMNS if res[c] is not None}, index=index
        ),
    )
