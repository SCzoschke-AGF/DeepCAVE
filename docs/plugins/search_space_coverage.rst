Search Space Coverage
=====================

The Search Space Coverage suite is available under Configuration Analyses and
uses the globally selected run or group. Coverage statistics are independent of
objective values; optional cell-performance coloring and elite-trial selection use objective scores.

Overview, marginal coverage, and the selected parameter-pair scatter are
available immediately. Opening the page, selecting parameters, changing settings,
and receiving additional trials never start an expensive analysis.

Diagnostic workspace
--------------------

Five internal tabs keep each question in its own view:

* **Overview** shows trial counts, parameter types, and the recorded sampler.
  The search-space definition is collapsed initially. Samplers
  are read from run metadata; missing sampler metadata is labelled as not recorded.
* **Univariate** shows distribution plots and KPIs for all parameters, grouped
  by type and sorted by largest gap within each group.
  Frequency tables and interpretation notes live in collapsed parameter details.
* **Pairwise** displays a clickable coverage matrix with Coverage at Ref. Radius,
  Distribution Discrepancy (DD), and Covering Radius for continuous, integer, ordinal,
  categorical, and mixed pairs. A cell selects the scatter and pair KPIs.
  Manual parameter selection works before computing the matrix. The ranking table
  is available under **Show detailed table**.
  X and Y selectors span the plot panel. The cell-color legend sits below the plot.
  Pair metrics appear above the scatter plot in the same panel.
  All matrix colors express **Coverage concern**: light cream means low concern,
  and dark rust/bordeaux means high concern. Cell labels retain the original
  metric. Heatmap tooltips are disabled; cells remain clickable.
  Text contrast follows the cell background.
  The 2-D plot combines three independent layers, controlled by a compact toolbar
  below the plot: **Cell coloring** (None, Density, Performance), **Trial markers**
  (None, All, Elites), and the **Highlight empty cells** switch. Defaults are
  Density, All, and highlighting enabled. Both content layers cannot be set to None.
  Density uses the existing occupancy grid and trial-count legend; Performance
  aggregates the best finite objective per cell and shows a continuous objective
  scale. Coverage metrics always use all jointly active trials, including when
  markers are hidden or restricted to elites.
  Continuous axes use sampling coordinates; discrete axes show
  original valid values, grouping support values when they exceed the bin limit.
  **Trial markers: Elites** shows only larger orange diamonds for the best successful
  trials. The header dropdown selects 20%, 10%, 5%, 2%, or 1% (default 10%).
  Ranking uses the first objective other than the synthetic Time objective and
  respects minimization/maximization; the objective name appears in the panel title.
  Trials without finite scores are excluded, and ties at the quantile threshold
  are included. Elite selection spans the run; only jointly active trials appear
  in the selected plot. Layer changes do not change coverage calculations or
  start worker jobs. Trial tooltips remain disabled; cell hover shows density or performance.
* **Global** places **Performance scoring of coverage candidates** to the right
  of Coverage Array and Improve Coverage (stacked on narrow screens). Its own
  **Compute** runs independent coverage-gap detection, candidate generation,
  and KDE scoring for the sidebar's **Main Objective**.
  Opening the page and changing controls never submit an expensive job.
  The compact histogram shows all generated candidates' log-density ratios
  relative to the best observed trial, with a dashed reference at zero.
  **Coverage Gaps** offers **Best Candidates** across all identified gaps and
  **Best per Gap** for the highest-scoring candidate in each gap with candidates.
  **Full Search Space** offers **Best Candidates** across the augmented pool and
  **Incumbent Distance** for selection across five distance strata. Click a table
  cell to inspect the configuration, raw/reference/relative scores, empirical
  pool percentile and geometric radius reduction. **Show full config** expands
  the complete values.
  Select rows across tabs to export their unique configurations together as TOML.
  Exports from this panel attach ``sampling_method = "objective_guided"`` in the
  ``[trial_user_attrs]`` table. Improve Coverage exports use ``"coverage_guided"``.
  The table applies to every configuration in the file and is separate from its
  hyperparameters. An Optuna importer must pass it as trial user attributes::

      import tomllib

      with open("coverage-plan.toml", "rb") as file:
          exported = tomllib.load(file)
      for parameters in exported["trials"]:
          study.enqueue_trial(parameters, user_attrs=exported["trial_user_attrs"])

  Optuna retains these attributes when the queued trial is executed. In the
  Sampler metadata selector, choose ``Trial: sampling_method`` to see the unique
  methods used in the study. Existing files without this metadata cannot
  distinguish the two origins automatically.
* The left **Global** column starts with **Combinatorial Coverage**: a measured resolution/strength
  **Coverage Array** for 2, 3, 4, and 8 levels. Each resolution shows the achieved
  strength and coverage at the next strength, so near-complete interactions remain
  visible even when the strict strength is low. Every combination of every group
  must be covered to reach a strength; all lower strengths are then complete too.
  Select a resolution to see its coverage strip and groups preventing the next
  strength. Compact KPIs count analyzed groups, fully covered groups and the largest
  missing count. The two-column group table combines missing counts and coverage;
  neutral parameter tags wrap even for long names. Groups are sorted by missing
  count across the complete result, with deterministic ties. Initially five groups
  are visible; show ten, twenty or all. An AND parameter filter updates the table,
  KPIs and discrete missing-count distribution, including fully covered groups.
  Click a group to load its actually missing level tuples, paginated in sets of
  twenty. Cells show the actual value ranges saved by the original discretization
  instead of abstract level labels; categorical values remain directly readable.
  Collapsed level definitions retain the mapping. Filtering, changing the display limit and tuple
  pagination reuse saved results without starting coverage or reference jobs.
  The distribution shows observed groups only: the global random baseline does not
  provide group-specific calibration. Older cached results remain visible and ask
  for a manual refresh before the new group diagnostics are available.
  Click the same row again to close its details; selecting another row switches
  the diagnosis to that resolution.
  Strength is shown relative to the number of varying parameters (for example,
  ``t = 4/6``). Beneath it, **max. feasible strength** shows the upper bound imposed
  by the trial count. This bound is necessary, not sufficient, for a covering array
  to exist. **Method & level definitions** provides the calculation details. Each resolution is evaluated
  up to its first incomplete strength, the parameter count, or the trial/work limit;
  there is no fixed cap at strength 6. Uncomputed strengths are marked explicitly.
  An exact strength of zero means marginal coverage is incomplete. There is no
  additional parameter-group selector or duplicate pairwise drill-down.
  A dash means full coverage requires more trials; an ellipsis means exact
  enumeration exceeds the work limit. Strength is shown as a lower bound when
  higher feasible strengths remain uncomputed. Work is bounded to 100,000 groups
  and 20 million trial/group projections per resolution; groups are never sampled.
  Continuous levels follow the theoretical sampling CDF; ordered discrete values
  are grouped near theoretical quantiles while keeping every level nonempty.
  Categories and ordinals retain their original values, so mixed group sizes are
  supported. Constants are excluded. This first version requires independent
  parameters without conditions or forbidden combinations. Only successful trials
  contribute; repeated successful configurations remain in the history.
  A single **Compute coverage** / **Refresh** button in the header updates both
  observed coverage and the random baseline in one worker job. The header also
  shows the reference count and update age. Each row displays observed next-strength
  coverage as a point on a zoomed track, alongside the random 5–95% band and
  dashed median. Its tooltip reports the percentile and whether coverage falls
  below, within or above the usual random range. All rows share the smallest lower
  and largest upper endpoint across their zoomed ranges, making the points and bands
  directly comparable. Each row labels these shared endpoints.
  The strength badge's tooltip includes the corresponding random strength
  distribution. Constant reference distributions
  have no percentile; censored strength estimates are labelled as lower bounds.
  Calibration simulates complete studies of the same size, preserving dependence
  between groups. Reference designs and seed apply; reference sample count does not.
  Each simulated study is evaluated at least through the observed next strength,
  even if the simulation encounters a gap earlier, so coverage comparisons always
  use all reference studies at the same interaction strength.
  Older references without medians or strength samples are marked for refresh;
  their available coverage bands remain visible without inventing missing values.
* **Growth** includes Coverage Radius and uncovered regions. Expanding radius details
  shows distances and a selectable list of region parameters. It also shows one
  growth metric at a time: p95 radius, maximum radius, centered
  discrepancy, pairwise occupancy, or marginal maximum gap. An optional random
  overlay is enabled only after its independent calculation and only when trial
  fingerprints and reference settings match the realised trajectory. The random
  job also contains its own realised trajectory and can be viewed independently.

**Analysis settings** in the header opens a drawer for simulation counts and seed.
Tab switches, metric changes, matrix clicks, region selection, and opening settings
only change the view; they never submit calculations.

Trial requirements forecast
---------------------------

The Coverage Array includes **Additional trials**, with separate **Next** and
**Full** targets. **Compute forecast** starts an independent background job;
opening the page or changing settings does not start computation. The default
80% means an 80% probability of reaching **100% coverage** of the target strength,
starting from the existing successful configurations. Full strength always means
all varying parameters, independently of the current trial-count feasibility bound.
Constants do not contribute to strength. If current strength is only a lower bound,
the next incomplete strength is unknown and its forecast is unavailable.

The sampling model is independent random sampling from the displayed ConfigSpace,
including its category weights, discrete support, steps and distributions.
Continuous levels partition the theoretical sampling CDF and have equal masses;
discrete bin masses are calculated from the configured distribution. Observed
TPE frequencies are never used to infer random probabilities. For groups, the
displayed merged ConfigSpace defines the future distribution; this is not an
inferred mixture of member studies. Forecasts assume future configurations
contribute to coverage; they do not predict failures, pruning or adaptive TPE
behaviour. Conditional spaces, forbidden combinations and unknown distributions
are explicitly unsupported.

Next-strength Monte Carlo continuations share the same historical missing-tuple
state and use independent reproducible seeds. The default is 2,000 continuations;
the detail view reports 95% confidence intervals for the estimated quantile.
Any incomplete continuation or exhausted runtime/work budget produces a censored
result without a quantile from the successful subset. A conservative sufficient
budget may still be available. Large t-way calculations use a union bound that
remains valid for dependent coverage events. Such a bound is labelled **bound**,
not displayed as an estimated quantile.

Full-strength forecasts count unique historical level configurations. Small
uniform spaces use an exact occupancy chain; nonuniform spaces with at most twelve
missing coupons use inclusion-exclusion. Larger supported coupon sets use a
labelled Poisson approximation, with rigorous bounds on the exact quantile.
Large uniform spaces require only total and missing counts, without enumerating
the Cartesian product. Large nonuniform spaces use conservative bounds when
explicit coupon enumeration would exceed the configured limit.

Analysis settings provide probabilities of 50%, 80% and 95%, simulation count,
trial horizon and a shared forecast time limit. The API additionally exposes tuple,
group, projection and explicit-coupon limits through ``forecast_options``.
Results retain per-target statuses, actual simulation counts, seed, limits,
binning definitions and probabilities, search-space hash and algorithm version.
They are cached separately from the random baseline. Changes to trials, search
space, settings or algorithm mark forecasts stale; only explicit recomputation
starts a new job. A forecast is shown beside measured coverage only when their
source fingerprints match. Existing coverage and baseline values are unchanged.

Use ``SearchSpaceCoverage.process(run, {"analysis": "forecast", ...})`` or
``compute_coverage_forecast(data, options, observed=existing_coverage)`` for API use.
The latter can reuse an existing measured snapshot.

Improve Coverage
----------------

The **Global** tab includes an expandable **Improve Coverage** planner. It uses
the selected run or the existing merged group search space, including the minimum
and maximum bounds across group members. The planner supports independent search
spaces regardless of the sampling method. Missing or incorrect sampler metadata
does not prevent planning. Conditions and forbidden clauses are rejected.

Select the resolution used by the Coverage Array (2, 3, 4 or 8 levels). Selecting
an array row also selects that resolution for planning. Categories and ordinals
retain all original values; constants do not increase strength. Choose:

* **Maximize Coverage**: generate up to the required additional trial budget.
* **Minimize Trials**: seek full target coverage with an optional maximum trial
  budget. This is a heuristic search, so the result need not use the fewest trials.

The default target is the next incomplete strength. Custom and maximum strength
are also available. Unlike the overview calculation, planning measures the selected
strength even when there are too few observed trials to reach it. Advanced settings
control search time (0.1–120 seconds) and seed. Numerical proposals use the same
sampling CDF, level boundaries and step lattices as the measured array.

Only **Generate plan** or **Recompute plan** starts a worker job. Opening the
section, selecting a resolution or changing settings never starts planning or
random-baseline jobs. **Cancel** retains the previous completed plan.

The saved result shows observed and projected coverage separately, a cumulative
projection and a paginated table of concrete parameter values and marginal gains.
Select a table row to inspect its validated configuration and the combinations it
would newly cover. Observed coverage changes only when successful trials are
actually recorded. New trials or changed settings mark the plan as outdated; it
remains available until an explicit recomputation. Plans persist with the other
coverage results across page navigation and server restarts; clearing plugin caches
removes them. Planning never executes trials or modifies the source study.

Search uses greedy selection with missing-tuple completion, random candidates,
mutations and local improvement. Redundant configurations are removed from complete
Minimize Trials plans. Gains count each combination once, including overlap between
proposals. A fixed-group lower bound reports the minimum number of additional trials
that could possibly complete the target. If the budget is below that bound, full
coverage is explicitly marked impossible within that budget, while the improving
partial plan remains available. Other partial results do not prove impossibility.
Optimality is only reported when full coverage proves the maximum coverage objective,
or a complete Minimize Trials plan matches the lower bound.

Exact tuple accounting is bounded to 10,000 parameter groups, five million tuples
and 20 million observed trial/group projections. Oversized problems are rejected
with a request to reduce strength or resolution. Unbudgeted plans also stop at
1,000 additional trials. Search timeouts retain validated progress. Approximate
coverage and exact solvers are not part of this version.

Independent analyses
--------------------

Visible modules have their own **Run analysis** / **Recompute** button and run
through the existing DeepCAVE worker queue. Legacy Sampling distribution and
Random comparisons remain available through the Python API, outside the dashboard:

* Pairwise Coverage: nominal grid occupancy, coverage at the reference radius, Distribution
  Discrepancy, and maximum covering radius for every parameter type. Its systematic reference
  uses the number of valid joint-active trials.
  Select a matrix or ranking-table cell to update the parameter-pair scatter.
* Sampling distribution: mixed-space MMD and centered, L2-star, and wrap-around
  discrepancy, including their trajectories over approximately twenty nested trial
  prefixes. MMD uses a product of Gaussian ordered-coordinate kernels (width 0.2)
  and category equality kernels, with inactive values as a separate state. The
  nonnegative biased empirical MMD is compared with random designs of the same
  trial count using a shared reference sample. To bound work, MMD uses up to 1,024
  trials per checkpoint and 512 reference configurations; reproducible subsampling
  follows the same rule for observed and random histories. Details disclose the
  effective counts. Reference count and seed apply to this module.
* Coverage Radius & Holes: nearest-trial distance distribution, median, p90,
  p95, p99, maximum, and up to twenty distinct worst-covered reference points
  decoded into parameter values.
* Random comparisons: coverage relative to identically sized random designs,
  reporting median, mean, 5–95% interval, midrank percentile, and standardized
  deviation. Each discrepancy definition has its own comparison and trajectory
  band. Discrepancy need not decrease with every added trial; it evaluates
  uniformity rather than optimization performance.
* Coverage Growth: approximately twenty logarithmically spaced trial prefixes,
  including the final trial, with all five growth metrics.
* Random Coverage Growth: a separately started simulation with random mean and
  5–95% bands. Random trajectories use nested prefixes of full designs.

The two growth jobs are independent. The random-growth job can also be started
directly and includes the realised trajectory for comparison. Starting realised
growth does not start its random baseline.

The full-space MMD is a candidate distribution diagnostic, not a validated
guarantee of coverage. Synthetic validation found that its current product kernel
loses sensitivity as the number of parameters grows, and can miss absent
categories or combinations. See the :download:`kernel review and sensitivity study
<../validation/coverage_mmd/README.md>` for the reproducible protocol, measured
detection rates, and limitations. A result within the random range does not rule
out a coverage problem.

A separate :download:`randomized partitioning experiment
<../validation/coverage_partitions/README.md>` compares unvisited cell mass
against MMD on the same synthetic defects, including jointly calibrated selection
and fixed-partition forecasts. It is not integrated into dashboard metrics.

Reference designs defaults to 500; reference samples defaults to 2,048. Both
baselines use the same fixed reference points for observed and random designs.
The seed makes simulations reproducible. Settings take effect only on an
explicit start, and only affect the modules that use them.

Sampling coordinates and interpretation
---------------------------------------

Preprocessing is cached once per loaded run revision and reused by all modules.
Continuous parameters use their sampling CDF, including linear, logarithmic,
Normal, and Beta distributions. Discrete parameters use probability-mass
midpoints; category weights and metadata-defined integer/float steps are retained.
Inactive conditional parameters remain missing and contribute only when active
to marginal and pairwise statistics. Reference designs obey conditions, forbidden
combinations, and step lattices without mutating the original search space's RNG.

Only trials with ``Status.SUCCESS`` contribute to every coverage analysis and
plan. Failed, pruned and other unsuccessful trials are excluded. Overview counts
still show how many recorded trials were excluded. Repeated successful
configurations at different seeds or budgets remain in the history; they do not
cover new combinatorial tuples. Unique configuration counts are also shown.
Growth follows successful-trial history order rather than sorting configurations.

Continuous marginal coverage is occupied-bin fraction; discrete marginal coverage
is visited-value fraction. Min/max range fraction is in original value coordinates,
while normalized gaps and edge gaps are in sampling coordinates. The largest raw
gap is between adjacent observed numerical values. Continuous plots mark the
largest normalized gap with an orange bracket, boundary markers, and a trial rug.
This includes search-space edge gaps: an explicit label identifies a
search-space boundary, while orange rug ticks identify actual observed trials.
Hover shows original boundary values and the width in transformed coordinates.
Bins strictly inside a gap are empty, but a gap inside one occupied bin remains
visible through the rug. Expected frequencies use a thin grey dashed reference.
Rug marks retain all active trials; gap boundaries are never inferred from bins
or the subsampled ECDF. With no active trials, no bracket or trial marks are drawn.
Integer missing runs count
unvisited lattice values, including edges. Frequency tables for ranges above 1,000
values show visited values only; their coverage and unseen counts still use the
complete theoretical range. Continuous plots use at most 1,000 ECDF points, while
the statistics use all trials. The KS statistic is descriptive, without an IID
significance claim for adaptive or repeated trials.

Integer ECDFs use original support values, including the configured step, rather
than sampling coordinates. The observed curve accumulates empirical counts; the
expected curve accumulates the configured discrete probability masses. Both are
step functions. Explicit integer probabilities can be supplied as
``meta={"probabilities": [...]}``, in ascending valid-support order, and are
normalized to sum to one. Otherwise the configured distribution determines the
masses, including nonuniform logarithmic distributions.

Integer KS distance is the maximum absolute CDF difference evaluated on the
discrete support. It is descriptive; no continuous-distribution KS p-value is
computed. For support above 1,000 values the plot shows selected valid support
points, while the distance remains exact. Parameters with no active observations
have an expected CDF but no empirical CDF or KS distance.

Classical cube discrepancy applies to the unconditional continuous projection;
the selected parameters are shown beside each result. It is unavailable when
there are no eligible parameters or the space contains forbidden combinations.
Discrete and conditional axes are not silently imputed into a uniform cube.
Discrepancy growth and baselines use the same projection as the observed design.

Nearest-trial distance is the root mean square of per-parameter squared distances.
Numerical and ordinal parameters use sampling coordinates. Categorical mismatch
and active/inactive mismatch contribute one; two inactive values contribute zero.
Constant parameters are excluded. The resulting radius lies between zero and one.
Uncovered regions are sampled candidates, rather than certified global holes.

Pairwise occupancy uses nominal cells and co-active trials. Some nominal cells
may be unreachable under conditions or forbidden combinations, so low occupancy
is a potential concern rather than proof of a sampling problem. Discrete axes
with more values than bins are grouped.

Pairwise geometric coverage evaluates the distance from the legal pair
projection to the nearest trial with both parameters active. A categorical
mismatch contributes one to the squared distance. The coverage curve shows the
fraction of the projection within each radius. The maximum covering radius
covers the entire projection, and the average distance is the integral of the
uncovered fraction over radius.

Two discrete axes use every legal combination. Numerical and ordinal pairs
query one KD-tree in blocks, while categorical pairs use the exact mismatch
metric. Mixed pairs integrate the nearest-trial distance along the legal
continuous intervals at every discrete value. Continuous rectangular domains
use clipped Voronoi cells. The block size controls the working set, and all
discrete ranks participate regardless of axis cardinality.

The pairwise summary compares the observed trials with a deterministic
space-filling arrangement of the same number of valid joint-active trials.
It uses the same legal support, metric and geometry for both curves and shows
the observed coverage at the reference covering radius. A continuous rectangle
uses the existing grid of midpoints. A mixed pair spreads points across legal
levels and uses equally spaced points within the selected intervals. Ordered
discrete ranks (numerical or ordinal), including pairs with one categorical
axis, use farthest-point selection. Two categorical axes prioritize distinct
rows and columns before filling free legal combinations. The arrangements
have no optimality guarantee. For fully discrete pairs, covering all legal
combinations gives a reference radius and mean distance of zero regardless of
repetitions. Continuous pairs with a legal projection beyond a single rectangle
can have geometric results without a reference arrangement.

A forbidden relation involving a continuous parameter makes pairwise geometry
unavailable, even when that parameter is outside the selected pair. This includes
relations within forbidden conjunctions. The interface displays **Unsupported search
space geometry** and identifies the relation in the tooltip. Coverage Curve,
Covering Radius, Average Distance and DD have no numeric results in these cases.
Nominal occupancy remains available. Recompute refreshes cached pairwise results.

Matrix colors use fixed attention scores from 0 to 1. Coverage at the reference
radius uses ``1 - coverage``, radius uses ``sqrt(radius)``, and DD uses the positive
part of Observed DD minus Reference DD. DD cells display the signed difference
in percentage points, with the unit in the matrix title. Values at or below
the reference have the lightest color.
Reference DD depends on the measurement scales, legal geometry and trial budget.
Pairs without a reference and self-pairs remain uncolored in the DD matrix.

Distribution Discrepancy
^^^^^^^^^^^^^^^^^^^^^^^^

DD is the largest absolute difference in probability mass over a family of
regions :math:`\mathcal R`.

.. math::

   DD = \sup_{R\in\mathcal R} |P_{\rm trials}(R) - P_{\rm uniform}(R)|.

DD lies between 0 and 1. For example, 18% means a maximum difference of 18
percentage points. Every valid joint-active trial contributes equal empirical
mass, including repeated trials. Each arrangement is scored exactly using its
coordinates and the legal support, independently of binning and random sampling.

* **Star Discrepancy** uses origin-anchored rectangles for two ordered axes
  (continuous, numerical discrete, or ordinal). A sweep compares cumulative
  observed counts with cumulative reference mass at the boundaries and on both
  sides of jumps. For unrestricted pairs the reference CDF factors as
  :math:`F_X(x)F_Y(y)`. An unobserved span of ordered ranks can be skipped when
  the empirical CDF is constant and the reference CDF is monotone. The sweep
  keeps one CDF row in memory.
* **Total Variation Distance** uses all subsets of legal categorical cells.
  It evaluates :math:`\tfrac12\sum_{i,j}|p_{ij}-q_{ij}|` by counting observed cells
  and adding the total mass of the unseen legal cells. Category labels and their
  encoding have no effect on a fixed arrangement's score.
* **Mixed Discrepancy** uses any categorical subset crossed with an ordered
  prefix. At each threshold the per-category mass differences are
  :math:`\delta_c`. The largest absolute subset difference is
  :math:`\max(\sum_c\max(\delta_c,0),\sum_c\max(-\delta_c,0))`. The calculation
  sweeps thresholds and sums these differences directly. Unseen categories
  contribute their full reference mass.

The uniform target uses counting measure for discrete values, including ordinal
ranks and numerical lattices. It uses length or area in the normalized Coverage
coordinates for continuous dimensions, including the sampling CDF on log scales.
For conditional or forbidden projections, the target normalizes the area,
length, or point count of the legal pieces in the highest dimension present.
Continuous forbidden relations are unsupported by the exact projector. The
univariate reductions agree with KS and TVD when they use the same reference
measure. Univariate diagnostics for weighted categories or integer sampling
distributions can use different reference masses.

**Observed DD** and **Reference DD** use the same theoretical target. Reference
DD scores the existing systematic coverage benchmark at the valid joint-active
trial budget. After covering all legal discrete cells, whole repetitions of
the support and a balanced remainder fill that budget. Reference DD can be zero
and describes the benchmark's configuration. Some continuous projections have
an exact Observed DD and no systematic reference. The detail view shows Observed
DD as a bar and marks Reference DD with a vertical line when available. The DD
tooltip explains any unavailable values.

The focused evaluator and dashboard checks passed 138 tests. They compare the
sweeps with independently enumerated rectangles and categorical subsets, verify
reference budgets and legal mass, and exercise the cached matrix and detail view.

Distribution Discrepancy benchmarks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``examples/api/benchmark_distribution_discrepancy.py`` reports timing and memory
for ``--micro``, ``--synthetic``, and ``--run PATH``. Measurements below use
Linux on an Intel Core i9-14900K, Python 3.10.19, NumPy 2.2.6, and one BLAS
thread (``OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1``). Microbenchmarks score
one arrangement against a product target. Each cell reports the median of five
timings in milliseconds and the separately traced peak allocation in KiB.

.. csv-table:: Trial scaling with 64 values per discrete axis
   :header: "Method and axes", "128 trials", "512 trials", "2,048 trials"

   "Star, continuous × continuous", 1.30 / 21.7, 7.03 / 78.5, 57.64 / 306.5
   "Star, continuous × ordered discrete", 1.14 / 17.7, 4.26 / 40.2, 17.34 / 148.2
   "Mixed, categorical × continuous", 0.68 / 14.9, 2.60 / 38.7, 10.11 / 146.7
   "Mixed, categorical × ordered discrete", 0.32 / 13.7, 0.38 / 23.2, 0.42 / 84.2
   Total Variation Distance, 0.06 / 7.7, 0.16 / 25.2, 0.61 / 86.0

.. csv-table:: Cardinality scaling with 512 trials
   :header: "Method and axes", "8 values", "64 values", "512 values"

   "Star, continuous × ordered discrete", 4.15 / 38.4, 4.26 / 40.2, 6.03 / 66.3
   "Mixed, categorical × continuous", 2.51 / 38.2, 2.60 / 38.7, 3.02 / 40.8
   "Mixed, categorical × ordered discrete", 0.09 / 22.3, 0.38 / 23.2, 1.83 / 39.9
   Total Variation Distance, 0.15 / 12.2, 0.16 / 25.2, 0.19 / 26.3

The synthetic summary used 256 trials over 80 parameters and returned all
3,160 pair scores. Pairwise analysis took 30.78 seconds and heatmap construction
took 0.07 seconds. Scoring the observed and reference arrangements accounted for
3.12 seconds of Star Discrepancy, 1.30 seconds of Mixed Discrepancy and 0.06
seconds of TVD. Process peak RSS was 234.1 MiB, up from 215.6 MiB after loading
the inputs and imports. The example ``logs/DeepCAVE/mnist_pytorch/run_1`` had
2,267 successful trials and 21 pairs. Its analysis took 1.56 seconds, including
0.33 seconds of Star Discrepancy, 0.07 seconds of Mixed Discrepancy and about
0.001 seconds of TVD. Heatmap construction took 0.17 seconds and peak RSS was
244.0 MiB.

For two predominantly unique ordered axes, the exact sweep can visit a quadratic
number of threshold pairs. It keeps workspace linear in the number of thresholds
and legal pieces. The constrained sweep also integrates the legal pieces at each
swept threshold. For mixed pairs, scoring work grows with the number of thresholds
and represented categories. TVD sorts the observed pairs and accounts for unseen
cells by their total mass. The full summary still incurs the cost of constructing
the existing geometry and its reference on each legal projection.

Historical geometry-only timings
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The benchmark evaluated all 52 example runs under ``logs/`` and all 5,573
distinct pairs of nonconstant axes within those runs. Of those, 4,899 pairs
produced a curve and 674 had no joint observations. All available curves in
this benchmark used exact geometry. One sequential pass took 42.67 seconds
of pair calculation time on an Intel Core i9-14900K with Python 3.10 and one
BLAS thread.

Each timing calls ``pair_geometry(..., curve=True)`` after run loading and
coordinate preparation. It includes the coverage curve, distances and the
balanced reference where applicable. DD, plotting and data loading are
outside the measured scope. BOHB and RayTune trials were read from the
versioned logs directly because their optional converters' dependencies were
unavailable. The RayTune records use the checkpoint's completed trial status.

.. csv-table:: Measured coverage calculations by example family
   :header: "Family", "Runs", "Pairs checked", "Curves", "Total (s)", "Slowest pair (ms)"
   :widths: 20, 10, 15, 15, 15, 25

   AMLTK, 7, 22, 22, 0.06, 12
   BOHB, 4, 168, 168, 8.57, 329
   DataFrame, 3, 13, 13, 0.04, 10
   DeepCAVE, 9, 117, 117, 3.99, 242
   LLM, 1, 6, 6, 0.69, 121
   NAS, 1, 561, 561, 4.81, 27
   Optuna, 6, 75, 75, 0.36, 7
   RayTune, 3, 3, 3, 0.01, 3
   SMAC3v1, 9, 4464, 3790, 22.63, 99
   SMAC3v2, 9, 144, 144, 1.52, 162

.. csv-table:: Slowest pairs by geometry and a previously reduced discrete pair
   :header: "Example under logs/", "Pair", "Geometry", "Time (ms)"
   :widths: 33, 40, 17, 10

   BOHB/run_3, dropout × num_channels, Mixed, 329
   BOHB/run_3, num_channels × weight_decay, Mixed, 328
   BOHB/run_3, learning_rate × num_channels, Mixed, 327
   BOHB/run_3, l2_decay × num_channels, Mixed, 323
   BOHB/run_3, dropout × learning_rate, Continuous, 274
   SMAC3v2/multi-objective/run_1, n_neurons × batch_size, Discrete, 162
   SMAC3v2/multi-fidelity/run_1, n_neurons × batch_size, Discrete, 161
   SMAC3v2/mlp/run_4, n_neurons × batch_size, Discrete, 159
   BOHB/run_3, batch_size × num_channels, Discrete, 46

The BOHB mixed pairs each use 481 continuous lines. The SMAC3v2 discrete
pairs each enumerate 67,479 combinations, and the BOHB discrete pair
enumerates 54,353. The largest sum of pair times for a single run was 4.81
seconds for ``NAS/nb301_cifar10/run_1`` across 561 pairs.

Caching and status
------------------

Modules expose ``not_run``, ``running`` (including queued), ``completed``, ``stale``,
and ``failed``. Each result records its trial fingerprint, trial count, analysis
version, and relevant settings. New trials or changed settings mark old results
outdated and leave them visible. Recalculation always requires **Recompute**.
An in-flight job uses its submitted snapshot; if more trials arrive, its completed
result is immediately marked outdated. Failures preserve any previous result.
Each active module exposes **Cancel**, which stops only that module's job and
preserves its previous result. Completed cards show the calculation timestamp and
simulation settings used. Older cached results remain visible as outdated after
the analysis version changes; new growth metrics become available on recomputation.

Results persist separately per run and module in the shared plugin-cache tree,
outside the run directories invalidated by run refreshes. **Clear Plugin Caches**
removes these results and the shared preprocessing cache. Jobs continue across
page navigation, and are collected when the suite is reopened.

Python API
----------

``SearchSpaceCoverage.process(run, {})`` returns only overview and univariate
results. For a single explicit expensive analysis, pass ``analysis`` as one of
``combinatorial``, ``combinatorial_baseline``, ``pairwise``, ``discrepancy``,
``radius``, ``baseline``, ``growth``, or
``growth_baseline``. The evaluator also exports separate calculation functions
for callers that want to reuse one normalized ``CoverageData`` snapshot.

For planning, use ``analysis="planning"`` with ``strategy="maximize_coverage"``
or ``"minimize_trials"``, ``resolution``, ``strength_mode="next"`` (or ``"custom"``
with ``target_strength``, or ``"maximum"``), ``max_additional_trials``,
``solver_timeout`` and ``seed``. The returned dictionary is the validated plan;
no trials are executed. Sampler metadata is not used to determine compatibility.

Coverage-hole-guided KDE scoring
-------------------------------

``deepcave.evaluators.coverage_candidates.score_coverage_candidates(run,
objective_id, directory, options)`` returns the hole-guided and full-space
candidate collections, sampled hole centers, and reference metadata.
Options are ``pool_size`` (default 2,000), ``holes`` (15),
``reference_samples`` (2,048), ``seed`` (42), ``global_pool_size`` (10,000),
and ``global_seed`` (42). Pool sizes are generation targets, not trial budgets.
``number_of_candidates`` (20) controls the Incumbent Distance selection budget.
Deduplication or a finite space can produce fewer candidates.
The summary counts the detected hole centers and actually generated candidates.

Coverage reuses ``prepare_coverage``, ``sample_reference_design`` and the existing
nearest-trial RMS sampling-space distance. It never uses objectives, fANOVA
weights, KDE scores or covering-array tuples. Holes are the largest distinct
sampled empty-ball centers, with IDs derived from their configurations. These
are sampled witnesses, not a certified partition into connected holes.

The existing CHR diagnostic defines centers and radii but no candidate-membership
rule. The new parameter-free geometric rule assigns a candidate to its nearest
current hole center and requires both:

* its distance to that center is strictly less than the center's CHR radius;
* its distance to that center is strictly less than its own nearest-observation
  distance, placing it in the center's Voronoi cell against observed sites.

Generation allocates alternatives preferentially to larger balls, without KDE
input. Hole detection and candidate generation each run once against the
observed configurations. Candidates retain their generation-hole attribution
and are ranked by KDE score. Neither observed trials nor the original
ConfigSpace RNG are modified.

``deepcave.evaluators.kde`` contains the production statistical primitives shared
with ``examples/api/benchmark_tpe_kde.py``. The Gaussian/Wang-Ryzin kernels,
declared-bound log/linear transforms, ordinal step indices, analytic leave-one-out
log-likelihood gradient, bounded L-BFGS-B limits, initialization and convergence
settings are unchanged. Log integers retain the benchmark's continuous log
relaxation. Production uses only the bounded fit and rejects convergence errors
or timeouts explicitly, without a normal-reference fallback. POSIX worker
processes enforce the existing 120-second per-density optimization limit.

Only successful historical trials with finite selected objective values train
the model. The best ``ceil(0.2 * n)`` trials form good; all remaining trials form
bad. Ordering respects the selected objective's direction, with ties broken by
original trial number then history row. Both groups need more observations
than nonconstant dimensions. Duplicated historical configurations remain training
observations. Generated configurations never become training observations.

Scores are ``log p(x | good) - log p(x | bad)``. The best historical configuration
is evaluated by exactly the same fitted model; its raw reference score is normally
nonzero. Subtracting it produces the relative score and places the histogram's
reference at zero. The anchor is intentionally in-sample, not independent
validation. A positive difference is a more favorable estimated density ratio,
not predicted accuracy, expected improvement or a success probability.

Fits are persisted as numerical arrays without pickle, keyed by the study's
configuration/distribution/status/objective fingerprint and implementation
version. Generated pools use a separate options-sensitive cache. Changes
to CHR settings reuse the historical fit and reference; changed trials or the
objective require a new fit after explicit Refresh. Worker failures and missing
prerequisites show concrete messages without example scores.

Supported spaces are fixed, unconditional uniform/log float and integer Optuna
distributions, including declared step grids and constants. Existing numerical
forbidden clauses remain enforced by legal reference sampling and configuration
validation. Categorical, ordinal, conditional, changing-distribution, Normal/Beta,
and explicitly weighted integer-distribution spaces are unsupported by this
scorer, even where the separate coverage diagnostics support them. The Optuna
converter retains a source-distribution audit to prevent silently fitting an
intersection of a changing space. A sidebar objective is scored individually;
there is no multi-objective acquisition or combined coverage/performance score.

Full-space KDE ranking and incumbent distance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The initial full-space sample remains objective-independent, excludes every
historical configuration regardless of status, and preserves the configured
sampling distributions. Geometry then uses the selected objective's best
successful finite historical trial as incumbent and the best ``ceil(0.1 * n)``
trials as elite. The elite differs from the KDE's best-20% good group.

``deepcave.evaluators.candidate_geometry`` reuses Lighthouse's normalized
ConfigSpace vectors and distance components. Distance is unweighted RMS over
nonconstant parameters, including logarithmic transformations. These are the
same ConfigSpace distances used by the near-optimal and performance-distance
analyses and the archived hybrid studies; coverage diagnostics retain their
existing sampling-CDF coordinates. Let ``R`` be the maximum elite distance from
the incumbent. Five equal-width bins have internal boundaries
``R/5, 2R/5, 3R/5, 4R/5``. Equality belongs to the right bin; bin 5 includes every
larger distance, including distances above ``R``.

The generator aims for 1,000 unique legal unseen configurations in each bin.
Only bins below that target receive additional configurations. Radial
sampling uses independent seed-derived streams per bin, random directions and
dimension-adjusted shell-volume radii within each feasible ray's box bounds.
It never clips out-of-bounds proposals. Decoding respects numerical grids;
the actual normalized distance is checked again after quantization, together
with distribution and forbidden-clause validation. Neither objective values
nor KDE scores guide these proposals once the geometry is defined.

Small finite grids (at most 50,000 combinations before forbidden-clause checks)
are enumerated to supply deficient bins or establish their exact shortage.
Other spaces have a limit of 100,000 radial proposals per deficient bin. A
degenerate ``R=0``, finite exhaustion or a sampling limit can leave bins below
the target. A sampling limit does not establish an exact shortage.

**Best Candidates** sorts the augmented pool by KDE score, independent of
distance. **Incumbent Distance** cycles through strata 1 through 5 and takes
each stratum's highest-scoring unused configuration. Candidate IDs break score
ties deterministically. The selector skips exhausted strata and returns up to
the requested number of unique configurations. With enough candidates, a
selection of 20 contains four from each stratum. Both views use the same KDE
model, scores and uncalibrated top-20% probabilities.

The distance table shows the selection rank, RMS distance and stratum. Its
summary shows the number selected from each stratum and highlights shortages.

Cache stages distinguish the objective-independent initial pool, objective-aware
geometry and augmentation, historical KDE models, scored pools and final
selection. Changing only ``number_of_candidates`` reuses the scored pool without
sampling, fitting or scoring again. Changed objectives, directions, values or
history invalidate affected stages. Old results are hidden until explicit
Compute recomputes the requested settings. KDE model versioning is independent
of sampling/selection versions.

``tests/test_evaluators/test_candidate_hybrid.py`` checks general geometry,
generation and selection contracts and uses self-contained frozen fixtures.
The archived CatBoost pool reproduces the exact 27 identities for the 14/13
split, mean score 5.0177401959435866 and mean pairwise RMS 0.27532818453370506.
The two XGBoost proposal-arm fixtures check the archived retrospective
exploitation/exploration splits. These are validation data only, with no
production dependencies on diagnostic scripts or model-specific rules.

``uv run --locked python -m tests.coverage_candidates_smoke`` computes a real
Fashion-MNIST study from ``logs/Optuna/nn_fashionmnist_mo/run_1``, renders the actual
Global workspace, and checks tabs, row selection, full config, zero reference
and Refresh with Playwright. It writes screenshots and source metadata to
``cache/coverage-candidates-demo/``. This harness substitutes local queue transport
for Redis/RQ and precomputes fits in the main process. Production still uses its
existing independent worker queue. Use ``--run`` and ``--objective`` for another
supported source. Chrome must be installed as described in ``RUNBOOK.md``.
