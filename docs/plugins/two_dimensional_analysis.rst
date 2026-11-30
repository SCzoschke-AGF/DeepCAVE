2-D Analyses
============

The 2-D Analyses plugin examines the empirical relationship between two hyperparameters and a
selected objective in an Optuna study. Select a study, objective, two different hyperparameters,
and the proportion of plottable trials that should be considered elite.

The toolbar contains the X and Y hyperparameter selectors, one **Bins** control for both axes,
and the **Elite** field for the elite proportion.

The upper-left heatmap shows approximate fANOVA interaction importances for all pairs of
non-constant features. It automatically runs the same heuristic screening used in Importances:
an 8 × 8 grid with 16 × 16 refinement of promising or numerically uncertain pairs and shifted-grid
checks. It uses 10 trees and the highest budget, reusing the shared fANOVA model cache. Scores show
the pure pair interaction after removing individual effects. Each pair appears once in the upper
triangle as a rounded tile with its score in percent, matching the hover; the diagonal and lower
triangle remain empty. A muted
gray–green–yellow scale runs from low to high interaction relative to the largest displayed score.
The currently selected feature pair has an outline. Hover
details show the approximate importance and screening status. Click a cell to select its column as
X and its row as Y for the empirical views. Changing the study or objective refreshes the
heatmap automatically. Feature and bin changes do not trigger
screening. No exact pair integrations are performed for this heatmap.

The lower-left **Search space coverage** panel shows a dedicated density heatmap
without a trial scatter. It follows the selected X and Y features, including selections made in the
fANOVA heatmap, and uses the shared bin count. Discrete support smaller than the requested bin
count uses fewer cells. Cell colors indicate the number of successful trials and highlight empty
cells; the only summary metric is **Empty cells**, shown as a percentage and count. Coverage always
uses the full configured space, including unobserved values.

The lower-right panel switches between **Best trial**, **Elite**, and **Contour**. It opens
on **Best trial**, which uses the same coverage grid and colors each cell
by its best finite value of the selected objective, honoring minimization or maximization. Brighter
colors indicate better values. Beige cells have no finite objective value. This view has no trial
scatter or coverage summary metrics. Feature selections and bin changes apply
to both plots; changing the objective updates the performance colors.

The upper-right plot shows successful trials with values for both selected features. **Cont.**
colors each point by the selected objective value, and **Rank** colors it by its study-wide trial
rank. **Discr.** uses a stepped colorbar with four study-wide rank groups.
**Top 10%** is the best decile, **Next 15%** covers the rest of the best quartile,
**Middle 50%** covers the two middle quartiles,
and **Bottom 25%** covers the last quartile. Tied trials share a rank. All three modes follow the
objective's optimization direction.

The **Elite** view groups both hyperparameters into joint bins and displays elite enrichment
relative to the selected global elite proportion. One is the expected baseline, values below one
are underrepresented, and values
above one are overrepresented. Cell labels retain the number of trials, while hover details also
show the raw elite rate and elite count. Unobserved cells remain neutral and distinct from observed
cells with zero enrichment. Favorable objective values and high enrichment use the bright end of
the shared Viridis color scale.

Empirical Objective Surface
---------------------------

The **Contour** view shows the median objective in each joint bin. For two numeric
parameters the median is rendered as a contour plot. Missing joint bins remain empty and no surrogate model or
value imputation is used.
If either parameter is categorical or ordinal, an objective heatmap is shown instead because
interpolation between categories would not be meaningful. The Viridis direction follows the
objective direction, so the bright end consistently represents better values.

The shared **Bins** control sets the numeric bin count for both axes in the elite-enrichment and
objective-contour plots. Categorical features continue to use their categories.

Numeric axes use four equally wide bins by default, using logarithmic spacing for logarithmic
hyperparameters. Numeric parameters with no more than four observed values, categorical
parameters, and ordinal parameters are displayed discretely. Elite thresholds and rankings honor
the selected objective's optimization direction, and ties at the threshold are included.

Cost Analyses
-------------

Below the objective plots, **Cost Analyses** shows feature interactions and a shared plot
for trial duration in seconds. Use **Scatter** to switch between **Cont.**, **Discr.**, and
**Rank**, or **Bin** to select **Best trial**, **Elite**, or **Contour**.
**Best trial** shows the duration of the trial
with the best selected objective value in each cell, matching the performance heatmap above.
Cells are empty when the best trial has no valid duration. **Elite** highlights where short
trials concentrate, and **Contour** shows the median duration. These plots share the X and
Y features, bin count, and elite proportion
with the upper plots. The duration interaction heatmap updates automatically when the study changes.
Only successful trials with valid durations are included.
