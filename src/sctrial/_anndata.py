"""Typed access to the fields of an in-memory AnnData.

anndata annotates ``X``, the layers, ``obsm`` and ``obs`` for every backend it
supports: on-disk sparse datasets, lazily loaded tables and array-API arrays.
The functions of this package compute on matrices and tables held in memory.
The accessors below state that once, so that their callers are type checked
against the in-memory types. Each returns the stored object itself: nothing is
copied or converted.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Union, cast

import numpy as np
import pandas as pd
import scipy.sparse as sp

if sys.version_info >= (3, 10):
    from typing import TypeGuard
else:
    from typing_extensions import TypeGuard

if TYPE_CHECKING:
    from anndata import AnnData

    SparseMatrix = Union[sp.spmatrix, sp.sparray]
    Matrix = Union[np.ndarray, SparseMatrix]

__all__ = ["as_matrix", "is_sparse", "obs_frame"]


def obs_frame(adata: AnnData) -> pd.DataFrame:
    """Return ``adata.obs``, typed as the pandas DataFrame of in-memory data."""
    return cast("pd.DataFrame", adata.obs)


def as_matrix(values: object) -> Matrix:
    """Return a matrix of an AnnData, typed as a NumPy array or a SciPy sparse matrix.

    Use it for ``adata.X``, a layer, ``adata.raw.X`` or an array of ``adata.obsm``.
    """
    return cast("Matrix", values)


def is_sparse(values: object) -> TypeGuard[SparseMatrix]:
    """Return ``scipy.sparse.issparse(values)`` in a form that narrows the type."""
    return bool(sp.issparse(values))
