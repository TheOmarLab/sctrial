:og:description: How to prepare an AnnData object for sctrial: the participant, visit and arm columns, expression layers, checks before analysis, and input from 10x Genomics Cell Ranger output or a Seurat object.

Preparing data
==============

sctrial analyzes one `AnnData <https://anndata.readthedocs.io>`_ object that holds the cells of all
participants and visits. This page lists what the object must contain, shows how to check it, and
shows how to build it from 10x Genomics output or from a Seurat object.

What the AnnData object must contain
------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Item
     - Location
     - Notes
   * - Participant identifier
     - Column of ``adata.obs``
     - One label per participant, the same at every visit of that participant.
   * - Visit
     - Column of ``adata.obs``
     - One label per time point, for example ``"Pre"`` and ``"Post"``. Each analysis names the
       visits to compare, baseline first.
   * - Arm or group
     - Column of ``adata.obs``
     - Two labels, for example ``"Treated"`` and ``"Control"``. Not needed for a single-arm study
       (``arm_col=None``).
   * - Cell type
     - Column of ``adata.obs``
     - Optional. Needed for analyses by cell type and for cell-type proportions.
   * - Normalized expression
     - ``adata.X`` or a layer
     - Log-normalized values, used for estimation and for gene-set scores. The functions read
       ``adata.X`` unless ``layer`` names a layer.
   * - Raw counts
     - ``adata.layers["counts"]``
     - Needed by :func:`~sctrial.preprocessing.add_log1p_cpm_layer` and by the pseudobulk
       functions.

The column names are chosen by the user and given once in a
:class:`~sctrial.design.TrialDesign`. Labels are compared exactly as written. Each participant
belongs to one arm, and a participant enters a longitudinal analysis when it has cells at both
visits.

.. code-block:: python

   import sctrial as st

   design = st.TrialDesign(
       participant_col="participant_id",
       visit_col="visit",
       arm_col="arm",
       arm_treated="Treated",
       arm_control="Control",
       celltype_col="cell_type",
   )

Normalization
-------------

With raw counts in ``adata.layers["counts"]``,
:func:`~sctrial.preprocessing.add_log1p_cpm_layer` adds the layer ``"log1p_cpm"``: the counts per
million (CPM) of each cell, transformed as log(1 + CPM).

.. code-block:: python

   adata = st.add_log1p_cpm_layer(adata, counts_layer="counts")
   res = st.did_table(adata, ["GZMB"], design, visits=("Pre", "Post"), layer="log1p_cpm")

Values normalized with another tool are used as they are, from ``adata.X`` or from a layer.

Checks before analysis
----------------------

.. code-block:: python

   design.validate(adata, include_celltype=True)
   messages = st.validate_adata(adata, design)
   report = st.diagnose_trial_data(adata, design)
   n_paired = st.count_paired(adata.obs, "visit", ["Pre", "Post"], participant_col="participant_id")

- ``design.validate`` raises an error when a column is missing or a named arm label is absent.
- :func:`~sctrial.validation.validate_adata` returns a list of messages on missing columns and
  values, the number of participants and visits, and the presence of raw counts.
- :func:`~sctrial.validation.diagnose_trial_data` returns the numbers of cells, participants,
  visits and arms, the participants with both visits, and the cells per participant and visit. It
  warns when fewer than four participants have both visits and when a participant has fewer than
  10 cells at a visit.
- :func:`~sctrial.datasets.count_paired` returns the number of participants with cells at both
  visits.

The difference-in-differences needs at least four participants with both visits.

From 10x Genomics Cell Ranger output
------------------------------------

Each sample is read with `scanpy <https://scanpy.readthedocs.io>`_, the samples are combined, and
the study columns are added from a sample sheet with one row per sample (columns ``sample_id``,
``path``, ``participant_id``, ``visit`` and ``arm``).

.. code-block:: python

   import anndata as ad
   import pandas as pd
   import scanpy as sc

   samples = pd.read_csv("samples.csv")

   adatas = {}
   for row in samples.itertuples():
       sample = sc.read_10x_h5(row.path)  # filtered_feature_bc_matrix.h5
       sample.var_names_make_unique()
       adatas[row.sample_id] = sample

   adata = ad.concat(adatas, label="sample_id", index_unique="-")
   adata.obs = adata.obs.join(
       samples.set_index("sample_id")[["participant_id", "visit", "arm"]], on="sample_id"
   )
   adata.layers["counts"] = adata.X.copy()

``sc.read_10x_mtx`` reads the folder ``filtered_feature_bc_matrix`` in place of the HDF5 file.
``index_unique`` appends the sample label to each cell barcode, so that barcodes remain unique
across samples. Cell-type labels come from the annotation of the combined object by the user;
sctrial does not annotate cells. scanpy is installed with ``pip install "sctrial[plots]"``.

From a Seurat object
--------------------

`anndataR <https://anndatar.scverse.org>`_, an R package distributed through Bioconductor, writes a
Seurat object to an AnnData (H5AD) file.

.. code-block:: r

   library(anndataR)

   write_h5ad(seurat_obj, "study.h5ad", x_mapping = "data")

.. code-block:: python

   import anndata as ad

   adata = ad.read_h5ad("study.h5ad")

The default assay is written. The cell metadata become ``adata.obs``, the layers of the assay, such
as ``counts`` and ``data``, become layers of the same name, and ``x_mapping = "data"`` places the
normalized values in ``adata.X``. In a Seurat version 5 object whose layers are split by sample,
``JoinLayers()`` combines them before the file is written.

Next steps
----------

- :doc:`quickstart`: a first analysis.
- :doc:`analysis_by_design`: the function for each study design.
