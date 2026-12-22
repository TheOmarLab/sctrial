:og:description: Install sctrial and run a first difference-in-differences analysis of a two-arm single-cell RNA-seq study with 141,553 cells from 12 participants. The example runs as pasted and its output is shown.

Quickstart
==========

`sctrial` provides a trial‑aware API for the analysis of single‑cell data from clinical studies.

First analysis
--------------

.. code-block:: bash

   pip install sctrial

The example runs as pasted. It downloads one file of 28 MB with the 141,553 cells of the 12
participants of a study of triple-negative breast cancer, in which tumor biopsies were collected
before and after treatment with paclitaxel and atezolizumab (``anti-PDL1+Chemo``, six participants)
or paclitaxel alone (``Chemo``, six participants) (`Zhang et al., Cancer Cell 2021
<https://doi.org/10.1016/j.ccell.2021.09.010>`_; Gene Expression Omnibus (GEO) accession
GSE169246). The file holds the
log-normalized expression of 315 genes, the genes of the signatures of the
:doc:`TNBC tutorial <tutorials/example_tnbc_zhang>`.

.. code-block:: python

   from urllib.request import urlretrieve

   import anndata as ad
   import sctrial as st

   url = (
       "https://github.com/TheOmarLab/sctrial/releases/download/v2.1.0/"
       "tnbc_zhang_2021_signature_genes.h5ad"
   )
   urlretrieve(url, "tnbc_example.h5ad")
   adata = ad.read_h5ad("tnbc_example.h5ad")

   # 1. Study design: two arms, two visits
   design = st.TrialDesign(
       participant_col="participant_id",
       visit_col="visit",
       arm_col="arm",
       arm_treated="anti-PDL1+Chemo",
       arm_control="Chemo",
       celltype_col="cell_type",
   )

   # 2. Gene-set score of each cell
   gene_sets = {
       "Cytotoxicity": ["GZMA", "GZMB", "PRF1", "GNLY", "NKG7"],
       "Exhaustion": ["PDCD1", "CTLA4", "HAVCR2", "LAG3", "TIGIT"],
   }
   adata = st.score_gene_sets(adata, gene_sets, method="zmean", prefix="ms_")

   # 3. Difference-in-differences (DiD) between the arms; the participant is the unit
   features = ["ms_Cytotoxicity", "ms_Exhaustion"]
   results = st.did_table(adata, features, design, visits=("Pre", "Post"))
   columns = ["feature", "beta_DiD", "ci_lo_DiD", "ci_hi_DiD", "p_DiD", "n_units"]
   print(results[columns].round(3))

.. code-block:: text

              feature  beta_DiD  ci_lo_DiD  ci_hi_DiD  p_DiD  n_units
   0  ms_Cytotoxicity    -1.185     -3.443      1.073  0.304       12
   1    ms_Exhaustion     0.535     -1.843      2.913  0.659       12

``beta_DiD`` is the additional change from ``Pre`` to ``Post`` in the ``anti-PDL1+Chemo`` arm
relative to the ``Chemo`` arm, in standard deviations of the outcome, with its 95% confidence
interval; ``n_units`` is the number of participants in the model. The estimate for the cytotoxicity
score is negative: from ``Pre`` to ``Post`` the mean score decreased in the ``anti-PDL1+Chemo`` arm
and increased in the ``Chemo`` arm. Its confidence interval includes zero, so with 12 participants
the data are compatible with no difference between the arms.

Reading the file, scoring and estimation take about one second on a laptop (measured with version
2.1.0 on an Apple M4 Max). ``celltype="CD8 T cell"`` restricts the analysis to one cell type, and
``use_bootstrap=True`` adds a wild cluster bootstrap, which is recommended for small cohorts.

:func:`~sctrial.plotting.plot_trial_interaction` shows the mean of a feature over participants by
arm and visit. Plotting needs ``pip install "sctrial[plots]"``.

.. code-block:: python

   ax = st.plot_trial_interaction(adata, "ms_Cytotoxicity", design, visits=("Pre", "Post"))
   ax.legend(title="Arm", frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))

.. image:: _static/quickstart_interaction.png
   :alt: Mean cytotoxicity score over participants by arm at the visits Pre and Post, with 95% confidence intervals. The mean increases in the Chemo arm and decreases in the anti-PDL1+Chemo arm.
   :width: 70%

The same steps with your own data
---------------------------------

The steps apply to any AnnData object with a participant, a visit and an arm column (see
:doc:`preparing_data`). In the blocks below, ``adata`` is that object, and the column names, labels
and genes stand for those of the study. :doc:`analysis_by_design` gives the function for other
study designs.

.. code-block:: python

   import sctrial as st

   # 1. Define Design (two-arm trial)
   design = st.TrialDesign(
       participant_col="pid",
       visit_col="visit",
       arm_col="arm",
       arm_treated="Treated",
       arm_control="Control",
       celltype_col="cell_type",
   )

   # For single-arm studies (e.g. vaccination, single-agent therapy):
   # design = st.TrialDesign(
   #     participant_col="pid",
   #     visit_col="visit",
   #     arm_col=None,  # No arm column needed
   #     celltype_col="cell_type",
   # )

   # 2. Preprocess (add log1p‑CPM layer)
   adata = st.add_log1p_cpm_layer(adata, counts_layer="counts")

   # 3. Score Gene Sets (module scores)
   gene_sets = {"Signature1": ["GENE1", "GENE2", "GENE3"]}
   adata = st.score_gene_sets(
       adata,
       gene_sets,
       layer="log1p_cpm",
       method="zmean",
       prefix="ms_",
   )

   # 4. Run difference-in-differences (DiD)
   res = st.did_table(
       adata,
       features=["ms_Signature1"],
       design=design,
       visits=("V1", "V2"),
   )

   # 5. Summarize & visualize
   print(st.summarize_did_results(res))
   st.plot_did_forest(res)

Common add‑ons
---------------

**Fluent workflow API**

.. code-block:: python

   # Chain common steps in a single workflow
   res = (
       st.workflow(adata)
       .add_log1p_cpm_layer(counts_layer="counts")
       .score_gene_sets(gene_sets, layer="log1p_cpm", prefix="ms_")
       .did_table(features=["ms_Signature1"], design=design, visits=("V1", "V2"))
       .result()
   )

**Pairing diagnostics**

.. code-block:: python

   # Count paired participants before longitudinal analysis
   paired = st.count_paired(adata.obs, "visit", ["V1", "V2"], participant_col="pid")
   print(paired)

**AUCell scoring (optional)**

.. code-block:: python

   # Requires: pip install pyscenic
   adata = st.score_gene_sets_aucell(
       adata,
       gene_sets,
       layer="log1p_cpm",
       prefix="aucell_",
   )

**Cross‑sectional comparisons**

.. code-block:: python

   cross = st.between_arm_comparison(
       adata,
       visit="V1",
       features=["ms_Signature1"],
       design=design,
       aggregate="participant_visit",
   )

**GSEA on DiD results**

.. code-block:: python

   gsea = st.run_gsea_did(
       adata,
       gene_sets="KEGG_2021_Human",
       design=design,
       visits=("V1", "V2"),
   )
   st.plot_gsea_heatmap(gsea, fdr_thresh=0.25, top_n=20)

**Pseudobulk export**

.. code-block:: python

   pb = st.pseudobulk_export(
       adata,
       genes=["IFNG", "GZMB", "NKG7"],
       design=design,
       visits=("V1", "V2"),
       celltype_col="cell_type",
   )

Next steps
----------

- :doc:`preparing_data`: required columns, checks and input from 10x Genomics output or Seurat.
- :doc:`analysis_by_design`: the function for each study design.
- :doc:`tutorials/example_tnbc_zhang`: the study of the first analysis, with 19 signatures.
- :doc:`tutorials/example_vaccine_immport`: vaccine trial with paired longitudinal data.
- :doc:`tutorials/example_immunotherapy_sade_feldman`: immunotherapy observational study.
- :doc:`tutorials/example_covid19_stephenson`: COVID-19 cross-sectional severity comparison.
