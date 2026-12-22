:og:description: sctrial is a Python package for participant-level differential analysis of longitudinal single-cell RNA-seq data from clinical trials and translational studies: difference-in-differences, paired comparisons, module scoring, pseudobulk, and power analysis.

sctrial: Design-Aware Participant-Level Inference for Longitudinal Single-Cell Studies
==============================================================================================

.. image:: https://github.com/TheOmarLab/sctrial/actions/workflows/test.yml/badge.svg?branch=main
   :target: https://github.com/TheOmarLab/sctrial/actions/workflows/test.yml
   :alt: Tests

.. image:: https://img.shields.io/badge/python-3.9%2B-blue
   :alt: Python

.. image:: https://img.shields.io/badge/License-MIT-yellow.svg
   :target: https://opensource.org/licenses/MIT
   :alt: License

**sctrial** is a Python package for participant-level differential analysis of longitudinal
single-cell RNA-seq data. Built on `AnnData <https://anndata.readthedocs.io>`_, it
aggregates cell-level measurements to participant-level summaries (pseudobulk) and applies
design-specific statistical methods (difference-in-differences, paired contrasts, and
cross-sectional comparisons) so that inference reflects the actual number of independent
biological units in the study.

Getting Started
---------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Interactive cell atlas
      :link: https://www.omar-lab.com/sctrial/atlas/

      Shows a single-cell study with two visits in a web browser. The hosted page opens with an
      example study and needs no installation.

   .. grid-item-card:: Quickstart
      :link: quickstart
      :link-type: doc

      Install the package and run a first analysis of a two-arm study.

   .. grid-item-card:: Preparing data
      :link: preparing_data
      :link-type: doc

      The columns of an AnnData object that sctrial reads, checks before analysis, and input from
      10x Genomics output or a Seurat object.

   .. grid-item-card:: Choosing the analysis
      :link: analysis_by_design
      :link-type: doc

      The function for two arms and two visits, paired samples before and after treatment, two
      groups at one visit, or more than two visits.

.. code-block:: bash

   pip install sctrial

See the :doc:`installation` guide for optional extras (plotting, gene set enrichment analysis,
Bayesian modules).
For end-to-end analyses on real clinical datasets, explore the :doc:`tutorials/index`.
To inspect a study with two visits in a web browser, open its AnnData (H5AD) file in the
:doc:`interactive cell atlas <interactive_atlas>`.

.. image:: _static/overview_figurev2.png
   :alt: sctrial overview: from scRNA-seq input through trial-aware analysis to statistical outputs
   :width: 100%
   :align: center

Key Applications
----------------

- **Difference-in-Differences (DiD)**: Participant fixed-effects regression for treatment
  effect estimation across arms and time points, with cluster-robust inference by default
  and an optional wild cluster bootstrap for small cohorts.

- **Paired within-arm contrasts**: Baseline to post-treatment comparisons with paired statistical tests and
  effect sizes (Cohen's d, Hedges' g).

- **Between-group comparisons**: Cross-sectional tests between two groups at a fixed time
  point, with cells aggregated to one value per participant.

- **Cell-type abundance**: Composition changes across conditions using proportion-based
  statistics and participant-level aggregation.

- **Gene Set Enrichment Analysis**: GSEA on DiD-ranked gene lists with support for Hallmark,
  KEGG, Reactome, and custom gene set collections.

- **Power analysis**: Sample size calculations, power curves, and minimum detectable effect
  sizes for two-arm DiD, single-arm paired and two-group designs.

- **Effect size estimation**: Confidence intervals on all key estimands.

Citing sctrial
--------------

If you use **sctrial** in your research, please cite:

  Vasanthakumari P, Valencia I, Aghmiouni MR, Magana B, Osrodek M, Le A, Coleman K, Omar M.
  **sctrial: Design-Aware Participant-Level Inference for Longitudinal Single-Cell Studies.**
  *bioRxiv* 2026. `doi:10.64898/2026.04.02.716219 <https://doi.org/10.64898/2026.04.02.716219>`_.

.. code-block:: bibtex

   @article{vasanthakumari2026sctrial,
     title = {sctrial: Design-Aware Participant-Level Inference for Longitudinal Single-Cell Studies},
     author = {Vasanthakumari, Priyanka and Valencia, Itzel and Aghmiouni, Maryam R. and Magana, Bryan and Osrodek, Marta and Le, Anh and Coleman, Kyle and Omar, Mohamed},
     journal = {bioRxiv},
     year = {2026},
     doi = {10.64898/2026.04.02.716219},
     url = {https://doi.org/10.64898/2026.04.02.716219}
   }

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Getting Started

   interactive_atlas
   study_designs
   analysis_by_design
   installation
   quickstart
   preparing_data
   concepts

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Tutorials

   tutorials/index

.. toctree::
   :maxdepth: 3
   :hidden:
   :caption: API Reference

   api/index

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Guides

   best_practices
   troubleshooting
   faq
   performance
   changelog
