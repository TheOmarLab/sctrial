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

Getting Started
---------------

Install sctrial and run your first analysis:

.. code-block:: bash

   pip install sctrial

See the :doc:`installation` guide for optional extras (plotting, GSEA, Bayesian modules),
then follow the :doc:`quickstart` for a complete walkthrough.
For end-to-end analyses on real clinical datasets, explore the :doc:`tutorials/index`.
To inspect a study with two visits in a web browser, open its H5AD file in the
:doc:`interactive cell atlas <interactive_atlas>`.

Citing sctrial
--------------

If you use **sctrial** in your research, please cite:

  Vasanthakumari P, Valencia I, Aghmiouni MR, Magana B, Omar M.
  **sctrial: Participant-Level Differential Analysis for Longitudinal Single-Cell Experiments.**
  *bioRxiv* 2026. `doi:10.64898/2026.04.02.716219 <https://www.biorxiv.org/content/10.64898/2026.04.02.716219v1>`_.

.. code-block:: bibtex

   @article{vasanthakumari2026sctrial,
     title = {sctrial: Participant-Level Differential Analysis for Longitudinal Single-Cell Experiments},
     author = {Vasanthakumari, Priyanka and Valencia, Itzel and Aghmiouni, Maryam R. and Magana, Bryan and Omar, Mohamed},
     journal = {bioRxiv},
     year = {2026},
     doi = {10.64898/2026.04.02.716219},
     url = {https://www.biorxiv.org/content/10.64898/2026.04.02.716219v1}
   }

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Getting Started

   study_designs
   analysis_by_design
   installation
   quickstart
   preparing_data
   interactive_atlas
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
