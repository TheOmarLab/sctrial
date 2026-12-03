Interactive cell atlas
======================

The interactive cell atlas shows a single-cell study with two visits in a web browser. It reads an
AnnData (H5AD) file on the user's device and needs no installation.

`Open the interactive cell atlas <https://www.omar-lab.com/sctrial/atlas/>`_

How to open a study
-------------------

- **Hosted page.** https://www.omar-lab.com/sctrial/atlas/ opens with an example study.
  **Open H5AD** reads a local file.
- **Local launcher.** ``python -m sctrial.interactive study.h5ad`` opens the file in the same atlas,
  served from the user's computer.
- **Single HTML file.** The same atlas is kept in the repository as
  ``design/interactive-mode/sctrial-interactive-preview.html``.

What the atlas shows
--------------------

- **Study mapping.** The atlas proposes the observation columns for cell type, participant, visit and
  arm, the expression matrix and the embedding, and presents them for review before the study opens.
- **Cell maps.** Cells are shown on the embedding at one visit, at the two visits side by side, split
  by participant, arm or another categorical study field, or as the change in cell density between
  the visits.
- **Gene expression and gene sets.** Any measured gene can be shown on the cells. Gene-set scores use
  an MSigDB collection or a local GMT file.
- **Paired gene set enrichment analysis (GSEA).** Genes are ranked by the mean of the
  within-participant differences between the two visits, and the null distribution is obtained by
  exchanging the visit labels within participants.
- **Participant analyses.** The study is summarized by participant, and a paired change, a comparison
  between arms or a difference-in-differences (DiD) is fitted, with the estimate and its 95%
  confidence interval.

The :doc:`changelog` describes each function in the entry for version 2.1.0.

Data handling
-------------

In each form the file is read on the user's device; expression values and study fields are not
uploaded.
