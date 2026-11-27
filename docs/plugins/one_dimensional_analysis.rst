1-D Analyses
============

The 1-D Analyses plugin examines how one hyperparameter relates to the selected objective in an
Optuna study. Choose the study and objective in the sidebar. The toolbar controls the hyperparameter
and the proportion of trials considered elite.

Objective Importance
--------------------

The left panel shows the estimated importance of each hyperparameter for the selected objective.
Click a bar or its label to select that hyperparameter in the scatterplot.

Trial performance
-----------------

The scatterplot shows the objective value for each successful trial at its observed hyperparameter
value. Use the legend to turn on lines for the per-bin median, tail percentile, or best objective.
The tail is the 90th percentile for maximization and the 10th percentile for minimization.

Elite range
-----------

Above the scatterplot, the thin purple line spans the smallest to largest parameter value among
elite trials. The thicker section spans the 25th to 75th percentile, and the dot shows the median.
For categorical parameters, a dot marks each category with at least one elite trial. Ties at the
elite threshold are included.

Turn on **Mark elite trials** to highlight individual elite trials in both right-hand plots.

Computational cost
------------------

The lower row shows **Cost Importance** on the left and trial duration in seconds on the right.
Both rows share the hyperparameter
selection. Clicking a bar or its label in either importance plot updates both plots on the right.
For numeric parameters, the duration scatterplot includes the binned median and interquartile
range. Categorical parameters use box plots with individual trial points.

Univariate coverage
-------------------

Below the two rows, the coverage histogram shows how successful trials are distributed across
the selected hyperparameter's defined search space. For continuous parameters, the gap label
reports the largest unobserved interval as a share of the full sampling space. For ordered
discrete parameters, it reports the longest run of unseen values as a share of all allowed
values. For unordered categories, it reports the overall share of unseen values.
