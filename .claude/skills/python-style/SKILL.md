---
name: python-style
description: Python coding rules for edge-rs, covering the thin PyO3 wrapper and the edge_rs package in python/ (edgeR, limma and NEBULA over the Rust core, with an AnnData layer). Use this skill whenever writing, editing, or reviewing Python code, including .py files or any code blocks tagged as Python. Covers beartype runtime validation, numpy and polars at the boundary, pandas only where AnnData demands it, match statements, type annotations, the astral toolchain (uv, ruff, ty), and a strong preference for functional/procedural code over heavy OOP. Apply these rules even when the user does not explicitly mention style.
---

# Python style (edge-rs)

## Hard rules
- Toolchain: `uv` for env and deps, `ruff` for lint and format, `ty` for type checking. No `pip`, no `poetry`, no `black`, no `isort`, no `mypy` unless a project predates this choice.
- Type annotations on every function signature, including private ones. Use PEP 604 unions (`str | int`, `list[str] | None`), not `Union` or `Optional`.
- `@beartype` on every function for runtime type validation. Yes, including private helpers.
- This package takes `numpy` arrays and returns `numpy` arrays or `polars` frames, and takes `AnnData` through the `anndata` extra. `pandas` appears only in `_anndata.py`, because AnnData's frames are pandas. Anywhere else, if a third-party returns a `pd.DataFrame`, convert it at the boundary with `pl.from_pandas(...)`.
- Array and string checks happen once, at the FFI boundary (`_validate.py`). `pandera` is not used here.
- `click` is for scripts only (`dev/vignettes.py`), not the package.
- `pathlib.Path` over `os.path`. Use `Path(p).suffix` not `os.path.splitext`.
- British English in docstrings and comments: `normalise`, `serialise`, `behaviour`.
- Keyword-only arguments via `*` for anything optional or boolean-ish.
- No numerics in Python. Anything heavier than validation and array coercion goes to the Rust core.

## Functional and procedural by default
Python is not Java. Prefer plain functions and modules over classes. A class earns its place only when at least one of the following is true:

1. **It carries state that multiple methods need.** `DgeList` and the fit records are the case here.
2. **It crosses a serialisation boundary.** Anything validated and deserialised from YAML/JSON.
3. **It is a structured record with behaviour.** Config objects with computed properties derived from stored fields.
4. **The framework demands it.** pytest fixtures.

If none of those apply, write a function. A `DataProcessor` class with a single `process()` method is a function with extra steps. A `ValidatorFactory` is almost always wrong.

### Structured records
For data containers:

- **`dataclass`** for purely internal records with no validation needs. Light, stdlib, no runtime cost beyond a normal class.

`pydantic` is not a dependency of this package. Do not add it; use a `dataclass` or a plain dict payload.

### Inheritance
- One level is fine. Two is suspicious. Three means you are writing Java.
- Mixins are acceptable for cross-cutting concerns.
- Prefer composition over inheritance.

### Refactoring smell-tests
If you see one of these, push back:

- A class hierarchy where the leaves are all near-identical except for one string. Use a single class with that string as a field.
- `*Manager`, `*Handler`, `*Coordinator`, `*Helper`, `*Service` classes that wrap one function. Just use the function.
- `__init__` that only assigns arguments to `self` with no validation or derived state, paired with one or two methods. This is a closure pretending to be a class. Write a function.
- `@staticmethod` on more than one method of a class. The class is a namespace, not an object. Use a module instead.

## Polars
Tabular output is polars. Lazy by default, one `.method()` per line in long chains, materialise late. No polars in the numeric path.

## Beartype
- Decorator goes immediately above the function, below any other decorator that depends on the wrapped signature.
- Beartype catches the wrong type. `_validate.py` catches the wrong shape, dtype or string choice before the call reaches Rust.
- Do not silence beartype with `Any`. If you genuinely cannot type something, write a comment explaining why.

## Dispatch and control flow
- `match`/`case` for any dispatch with three or more branches, especially over string tags:

```python
match init:
    case "spectral":
        ...
    case "pca":
        ...
    case "random":
        ...
    case _:
        raise ValueError(f"Unsupported init '{init}'")
```

- Always have a `case _:` arm that raises a descriptive error.

## Error handling
- Bad input raises `ValueError` or `TypeError` at the boundary with a message naming the argument. A custom exception class only if callers need to catch it separately.
- Catch narrow types. `except OSError as e: raise ValueError(...) from e` is fine; bare `except:` is not.
- Never swallow exceptions silently. If you intend to ignore one, log it and explain why in a comment.

## Docstrings
Google-style (`Args:`, `Returns:`, `Raises:`), as the package already does; mkdocstrings renders it. Example:

```python
def check_choice(value: str, allowed: frozenset[str], *, name: str) -> str:
    """Reject a string the core would silently fall back on.

    Args:
        value: The string passed by the caller.
        allowed: The keys the core recognises.
        name: Argument name, used in the error message.

    Returns:
        The value, unchanged.

    Raises:
        ValueError: If value is not in allowed.
    """
```

Every public function gets one. Internal helpers get a one-line summary minimum.

## Imports
- Top of file, three groups separated by blank lines: stdlib, third-party, first-party. Ruff handles ordering automatically with `ruff format`.
- Prefer explicit imports over `from x import *`.
- Module-level constants (for example `CONF` in `_validate.py`) are upper case and sit at the top of the module.

## Logging
- Standard `logging` module for libraries.
- Never `print()` in library code. `print` is for scripts and notebooks.

## Project layout
- maturin layout: `python/edge_rs/` holds the package, `python/src/` the PyO3 crate (lib `_edge_rs`), `python/pyproject.toml` and `python/Cargo.toml` sit next to them. `src/` at the repo root is the Rust core, not Python.
- Tests in `python/tests/`, run with `pytest`.
- Vignettes in `python/docs/vignettes/` are jupytext `.py` sources with generated `.ipynb` twins, built by `python/dev/vignettes.py`. Edit the `.py`, never the `.ipynb`.
- `pyproject.toml` declares dependencies, ruff and ty config. No `setup.py`, no `requirements.txt`.
- Pin via `uv lock`. Commit the lockfile.

## Things to refuse to write
- `import pandas` outside `_anndata.py`
- Numerics in Python (they go to the Rust core)
- `from typing import Optional, Union, List, Dict` (use built-ins and `|`)
- `pip install ...` in instructions (use `uv add` or `uv pip install`)
- Functions without type annotations
- Untyped `**kwargs` that swallow arbitrary keys
- `os.path.join` / `os.path.splitext` when `Path` is available
- Bare `except:` or `except Exception:` without re-raise
- `print()` in library code
- A class that exists only to hold one method (write the function)
- `*Factory`, `*Manager`, `*Service`, `*Helper` classes unless the framework actually demands it
- Multi-level inheritance hierarchies (more than one level deep) for plain data
- American spellings
