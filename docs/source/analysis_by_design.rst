:og:description: The sctrial function for each study design: difference-in-differences for two arms and two visits, paired samples before and after treatment, two groups at one visit, cell-type proportions, and more than two visits.

Choosing the analysis for a study design
========================================

sctrial matches the analysis to the design of the study. In every design the unit of inference is
the participant: the cells of a participant at a visit are summarized to one value before a model
is fitted. The table gives the estimand and the function for each design, and the sections that
follow show the call.

.. list-table::
   :header-rows: 1
   :widths: 30 38 32

   * - Study design
     - Estimand
     - Function
   * - Two arms, two visits
     - Difference-in-differences (DiD): the additional change in the treated arm relative to
       control
     - :func:`~sctrial.stats.did.did_table`
   * - One arm, paired samples before and after treatment
     - Average within-participant change
     - :func:`~sctrial.stats.comparisons.within_arm_comparison`
   * - Two groups at one visit
     - Between-group difference in participant-level means
     - :func:`~sctrial.stats.comparisons.between_arm_comparison`
   * - Responders and non-responders, two visits
     - DiD with the response group in place of the arm
     - :func:`~sctrial.stats.did.did_table`
   * - Cell-type proportions, two arms and two visits
     - DiD of the proportion of each cell type
     - :func:`~sctrial.stats.abundance.abundance_did`
   * - More than two visits
     - Difference between the arms in the trend over time, or a DiD at each visit against a
       reference visit
     - :func:`~sctrial.stats.timeseries.trend_interaction`,
       :func:`~sctrial.stats.timeseries.event_study_did`

The examples use an AnnData object ``adata`` with one row per cell (see :doc:`preparing_data`) and
the definitions below. ``features`` holds gene names or columns of ``adata.obs``, such as the
gene-set scores added by :func:`~sctrial.scoring.score_gene_sets`.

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
   features = ["GZMB", "PRF1", "MKI67"]

Two arms and two visits
-----------------------

Participants of a treated and a control arm are measured before and after treatment. The DiD is the
coefficient of the visit-by-arm interaction (the time-by-treatment interaction) in a model with
participant fixed effects. It estimates the additional change in the treated arm relative to
control.

.. code-block:: python

   res = st.did_table(adata, features, design, visits=("Pre", "Post"))

The table has one row per feature with the estimate (``beta_DiD``), its standard error and 95%
confidence limits (``se_DiD``, ``ci_lo_DiD``, ``ci_hi_DiD``), the p-value (``p_DiD``) and the
false discovery rate (FDR) across features (``FDR_DiD``). With the default ``standardize=True``
the estimate is in standard deviations of the outcome. The order of ``visits`` is baseline, then
follow-up, and sets the sign of the estimate.

``celltype="CD8 T cell"`` restricts the analysis to one cell type, and
:func:`~sctrial.stats.did.did_table_by_celltype` repeats it for every cell type. Standard errors
are cluster-robust by participant. For small cohorts, ``use_bootstrap=True`` reports the p-value
and the confidence limits of a wild cluster bootstrap (``p_DiD``, ``ci_lo_boot``, ``ci_hi_boot``);
see :doc:`concepts`.

Paired samples before and after treatment
-----------------------------------------

All participants receive the same intervention and are measured before and after it. The estimand
is the average within-participant change.

.. code-block:: python

   single_arm = st.TrialDesign(
       participant_col="participant_id",
       visit_col="visit",
       arm_col=None,
       celltype_col="cell_type",
   )
   res = st.within_arm_comparison(
       adata, arm="All", features=features, design=single_arm, visits=("Pre", "Post")
   )

With ``arm_col=None`` the value of ``arm`` is not used. In a two-arm study the same function gives
the change within one arm, for example ``arm=design.arm_treated``. The table reports ``beta_time``,
``se_time``, ``ci_lo_time``, ``ci_hi_time``, ``p_time`` and ``FDR_time``. With two visits the
estimate is the mean of the within-participant changes, in standard deviations of the outcome with
the default ``standardize=True``. Standard errors are cluster-robust by participant, and
``use_bootstrap=True`` is available as for the DiD.

Two groups at one visit
-----------------------

Two groups are compared at a single time point, for example two groups of disease severity, or the
two arms at baseline. The estimand is the between-group difference in participant-level means.

.. code-block:: python

   res = st.between_arm_comparison(adata, visit="Pre", features=features, design=design)

The groups are the two labels named in the design (``arm_treated`` and ``arm_control``).
``method="ols"`` (default) fits ordinary least squares to the participant-level means, and
``method="wilcoxon"`` applies the Mann-Whitney U test. The table reports ``beta_arm`` (treated
minus control), ``se_arm``, ``ci_lo_arm``, ``ci_hi_arm``, ``p_arm`` and ``FDR_arm``. With the
default ``standardize=True`` the OLS estimate is in standard deviations of the outcome; with
``method="wilcoxon"`` it is the difference in participant-level means on the scale of the feature.

Responders and non-responders
-----------------------------

A contrast that is not assigned by the investigator, such as the response to treatment, is analyzed
with the same DiD by naming the response column as the arm.

.. code-block:: python

   by_response = st.TrialDesign(
       participant_col="participant_id",
       visit_col="visit",
       arm_col="response",
       arm_treated="Responder",
       arm_control="Non-responder",
       celltype_col="cell_type",
   )
   res = st.did_table(adata, features, by_response, visits=("Pre", "Post"))

The estimate is the difference between responders and non-responders in the change from baseline,
in standard deviations of the outcome as for the two-arm DiD. Response is observed and not
assigned, so the estimate is a descriptive association. In a two-arm
study, :func:`~sctrial.stats.heterogeneity.test_treatment_heterogeneity` tests whether the DiD
between the arms differs between two subgroups of participants.

Cell-type proportions
---------------------

.. code-block:: python

   res = st.abundance_did(adata, design, visits=("Pre", "Post"))

For each cell type, its proportion among the cells of a participant at a visit is computed,
transformed (arcsine square root by default) and analyzed with the DiD model. The table has one row
per cell type with ``beta_DiD``, ``se_DiD``, ``p_DiD`` and ``FDR_DiD``. The estimate is on the scale
of the transformed proportion and is not standardized; a positive value indicates an increase of
the proportion in the treated arm relative to control. A cell type is tested when at least
``min_units`` participants (default 5) have both visits. The function applies to two arms and two
visits.

More than two visits
--------------------

For repeated measures at three or more visits in a two-arm study, two analyses are available.

.. code-block:: python

   visits = ("Baseline", "Week 3", "Week 6")

   trend = st.trend_interaction(adata, features, design, visits=visits, time_values=[0, 3, 6])
   by_visit = st.event_study_did(adata, features, design, visits=visits)

:func:`~sctrial.stats.timeseries.trend_interaction` tests whether the slope over time differs
between the arms (``beta_treat_trend``, ``p_treat_trend``, ``FDR_treat_trend``). The outcome is
standardized, so ``beta_treat_trend`` is in standard deviations of the outcome per unit of
``time_values``; ``model`` selects a linear, quadratic or cubic trend.
:func:`~sctrial.stats.timeseries.event_study_did` returns a DiD for each visit against the
reference visit, by default the first, on the scale of the two-visit DiD. When two or more visits
precede treatment, :func:`~sctrial.stats.timeseries.test_parallel_trends` tests for a difference
between the arms in the pre-treatment trend. In a single-arm study, each pair of visits is analyzed with
:func:`~sctrial.stats.comparisons.within_arm_comparison`.

Related steps
-------------

.. list-table::
   :header-rows: 1
   :widths: 22 26 26 26

   * - Step
     - Two arms, two visits
     - One arm, paired
     - Two groups, one visit
   * - Pathway enrichment
     - :func:`~sctrial.stats.gsea.run_gsea_did`
     - :func:`~sctrial.stats.gsea.run_gsea_within_arm`
     - :func:`~sctrial.stats.gsea.run_gsea_cross_sectional`
   * - Power
     - :func:`~sctrial.stats.power.power_did`
     - :func:`~sctrial.stats.power.power_paired`
     - :func:`~sctrial.stats.power.power_two_group`
   * - Sample size
     - :func:`~sctrial.stats.power.sample_size_did`
     - :func:`~sctrial.stats.power.sample_size_paired`
     - :func:`~sctrial.stats.power.sample_size_two_group`

Before an analysis, :func:`~sctrial.datasets.count_paired` counts the participants with both visits
and :func:`~sctrial.validation.diagnose_trial_data` summarizes participants, visits, arms and cells
(see :doc:`preparing_data`). After a DiD, :func:`~sctrial.stats.cv.loo_cv_did` refits the model
with each participant left out in turn, :func:`~sctrial.plotting.plot_trial_interaction` shows the
mean of a feature by arm and visit, and :func:`~sctrial.plotting.plot_did_forest` shows the
estimates with their confidence intervals.

Scope
-----

Two groups are compared at a time. In a study with more than two arms, the design names the two
arms to compare, and the cells of other arms are excluded with a warning. The methods are described
in :doc:`concepts`, and the :doc:`tutorials/index` apply each design to a public data set.
