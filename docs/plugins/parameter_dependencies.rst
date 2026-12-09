Parameter Dependencies & Interactions
=====================================

This Configuration Analyses view separates the realized sampling design from observed
conditional performance. It supports Optuna studies and Optuna-only groups, uses the global
objective selector, and requires at least two parameters. Repeated configurations count once
per trial. For groups, results describe the pooled trials, including possible between-study
differences; they do not adjust for study membership.

Parameter Dependencies
----------------------

The three heatmaps show sampling dependencies by parameter type. Floating-point parameters
are continuous. Integer, ordinal, categorical, and constant parameters are grouped as
categorical for these heatmaps.

- **Continuous × Continuous** shows mutual information (MI) in bits estimated by
  scikit-learn's ``mutual_info_regression`` on unbinned values. Its color scale runs from
  zero to the highest available MI value.
- **Continuous × Categorical** uses the same estimator with the continuous parameter as the
  target and the categorical parameter as a discrete feature. The score divides MI by the
  empirical Shannon entropy of the categorical parameter and clips the estimate to [0, 1].
  This estimates the fraction of categorical uncertainty resolved by knowing the continuous
  parameter.
- **Categorical × Categorical** uses normalized mutual information (NMI),
  :math:`2 I(A;B)/(H(A)+H(B))`, on a scale from zero to one.

Read scores within each heatmap. The two square heatmaps omit their diagonals. Constant
marginals and insufficient samples are shown as N/A. Each pair uses jointly active trials.
For mixed pairs, MI and entropy both exclude levels observed only once, and at least two
levels must remain. The tooltip shows MI in bits and counts all jointly active trials before
this level filter. Sampling includes failed trials and trials without a finite objective,
so switching the objective leaves the heatmaps' scores unchanged.

Categorical and ordinal parameters retain their declared levels. Numeric parameters with few
observed values retain exact levels; otherwise adaptive quantile bins are fitted to all sampled
values. The categorical heatmap, the binned NMI used in diagnostics, and the joint and performance
views use these bins where applicable. Bin count is configurable. Finite-sample bias,
cardinality, and binning affect binned NMI.

Click a heatmap cell to select the target and conditioning parameter. The observed-versus-expected
panel displays relative deviations from independence using the same joint table as the binned NMI:

.. math::

   E_{ij} = \frac{n_{i\cdot} n_{\cdot j}}{N},
   \qquad \mathrm{deviation}_{ij} = \frac{O_{ij}-E_{ij}}{E_{ij}}.

Hover shows observed and expected counts. Cells with zero expectation are unavailable, while
unobserved combinations with positive expectation show -100%. Descriptive NMI bands are Low below
0.10, Medium below 0.30, and High otherwise; these are not significance thresholds.

Conditional Performance
-----------------------

Click a heatmap cell to select the target and conditioning parameters.
Conditional curves show the median objective per
joint bin among successful trials with finite objectives. The support heatmap shows their cell
counts. Cells below the configurable minimum support remain gaps, including in categorical and
mixed parameter pairs. Curves are observations, not fitted causal effects or uncertainty bounds.

An effect is comparable only if **every observed conditioning region** supports at least two
common target bins, at least 60% of the observed target bins, at least one marginally optimal
target bin, and an optimum from each supported regional curve. Unobserved declared categories
do not count as conditioning regions. Sparse observed
regions do count and cannot be silently discarded to claim robustness.

Performance interaction measures the RMS spread between centered conditional median profiles
over these common target bins, divided by the pooled objective standard deviation. Centering
removes differences consisting only of a conditioning-parameter offset. Its descriptive bands
are Low below 0.10, Medium below 0.30, and Strong otherwise. There is no significance or
causal-interaction claim.

Sweet-spot stability is High when the supported profiles share at least one optimal target bin
and Low when their optima disagree. Objective direction is respected. Differences within 5% of
the pooled objective standard deviation are treated as ties. Flat profiles have no identifiable
sweet spot. Assessments apply to the shared supported bins and the selected resolution.

Interpretability
----------------

* **Robust**: low sampling dependency, low interaction, and a stable supported optimum.
* **Interaction**: sufficient overlap, but conditional profiles or optima change. This remains an
  empirical hint even when sampling dependency is high; it does not establish causation.
* **Potentially confounded**: high sampling dependency and insufficient shared support.
* **Insufficient support**: conditional comparison is unavailable with lower or undefined dependency.
* **Stable within observed overlap**: supported effects are stable despite sampling dependency.
* **Inconclusive**: supported conditional profiles are flat, without an identifiable sweet spot.

High MI alone never establishes confounding. These are descriptive diagnostics without a combined
confounding score; other parameters, optimization history, and unmeasured factors can still matter.
