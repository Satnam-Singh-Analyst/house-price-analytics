# Correction: Project_Report.docx describes an earlier version

`Project_Report.docx` documents a scikit-learn Random Forest Regressor
(200 trees), 5-fold cross-validation (R2 = 0.984), an 80% uncertainty range
from tree percentiles, ~98% square-footage importance, MAE approx $13,619 and
RMSE approx $17,381.

The current `app.py` contains no scikit-learn. It is a pure-NumPy OLS linear
regression. Verified current figures: R2 = 0.990, RMSE approx $15,130,
MAE approx $12,286, square-footage standardised-coefficient importance 83.1%,
default slider prediction approx $355,031.

The report's data description (synthetic data, KPI/correlation tables, the
-2.9% age-group price-per-sq-ft gap) still matches the current synthetic data;
only the model description diverged. The .docx binary has not been edited;
this note is the correction of record until the report is regenerated.
