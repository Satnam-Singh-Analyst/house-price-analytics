# House Price Analytics (Streamlit + NumPy OLS)

A Streamlit teaching/demo app that demonstrates an end-to-end regression
workflow: synthetic-data generation (or CSV upload), cleaning, EDA, an
Ordinary Least Squares (OLS) linear regression implemented directly in NumPy
(`np.linalg.lstsq`), hold-out evaluation, and an interactive prediction widget.

> **How this was built:** with AI assistance (Gemini), then audited line by line against the code and data. Claims below describe what the current code actually does, including its limitations.

## What the model actually is

- **OLS multiple linear regression** (pure NumPy, no scikit-learn), predicting
  `Price` from `SquareFeet, Bedrooms, Bathrooms, Age`, with an intercept term.
- 80/20 train/test split, fixed seed 42 (400 train / 100 test rows on the
  default data). There is **no cross-validation** and **no Random Forest** in
  the current code. An earlier version used a scikit-learn Random Forest;
  `Project_Report.docx` documents that earlier version and is superseded by
  this README and `app.py` (see `docs/REPORT-CORRECTION.md`).
- Feature importance is the standardised absolute coefficient
  (|coefficient| x feature standard deviation), normalised to sum to 1.
- The prediction band is an approximate 80% prediction interval,
  prediction +/- 1.28 x test-set residual standard deviation. It is not a
  confidence interval for the mean, and it ignores parameter uncertainty.

## Data

- **Default data is synthetic**: 500 properties, fixed seed 42, generated from
  a known linear formula
  `Price = 150*SqFt + 10,000*Beds + 15,000*Baths - 500*Age + N(0, 15,000)`.
  Features are independent uniform draws, which is unrealistic (no location,
  no correlation between floor area and bedrooms). High accuracy on this data
  shows the pipeline recovers the generating formula; it does not prove
  real-world valuation accuracy.
- **Real data:** upload a CSV with columns
  `SquareFeet, Bedrooms, Bathrooms, Age, Price` in the sidebar (for example a
  Kaggle House Prices extract mapped as `GrLivArea->SquareFeet`,
  `BedroomAbvGr->Bedrooms`, `FullBath->Bathrooms`,
  `YrSold-YearBuilt->Age`, `SalePrice->Price`). The app does not map Kaggle
  column names itself.
- Cleaning: coerce to numeric, drop rows with missing values, drop exact
  duplicates, drop non-positive price/floor area and negative
  bedrooms/bathrooms/age. There is **no outlier handling and no feature
  scaling**.

## Verified results on the default synthetic data

- Test-set **R2 = 0.990**, **RMSE approx $15,130**, **MAE approx $12,286**.
- Recovered coefficients approx: intercept $2,089; **$150.19/sq ft**;
  **+$9,176/bedroom**; **+$14,965/bathroom**; **-$489/year of age** — close to
  the true generating values ($150, $10,000, $15,000, -$500), which validates
  the implementation.
- Standardised-coefficient importance: SquareFeet **83.1%**, Bedrooms 6.8%,
  Bathrooms 6.3%, Age 3.8%. (The ~98% figure in the old report was Random
  Forest impurity importance from the earlier version.)
- Correlation of SquareFeet with Price approx 0.988.
- Properties older than 30 years average approx **2.9% less per sq ft** than
  properties aged 10 years or less (unadjusted comparison; the regression age
  coefficient is the cleaner estimate).
- Default slider prediction (2,000 sq ft, 3 bed, 2 bath, age 10) approx
  **$355,031**.

## Limitations

No location feature (the biggest real price driver), single train/test split,
model not refit on 100% of the data after evaluation, sliders can extrapolate
beyond the training ranges (the app now warns when they do), and the
age-group price-per-sq-ft comparison is unadjusted and illustrative, not an
investment model.

## How to run locally

```bash
git clone https://github.com/Satnam-Singh-Analyst/house-price-analytics
cd house-price-analytics
pip install -r requirements.txt
streamlit run app.py
```

## Repository structure

```text
app.py                  # data generation/cleaning, OLS model, Streamlit UI
requirements.txt        # streamlit, pandas, numpy (no scikit-learn)
docs/REPORT-CORRECTION.md
Project_Report.docx     # earlier Random Forest version - superseded, see docs/
README.md
```

## Disclaimer

Predictions are statistical estimates on synthetic/demo data and are not a
substitute for a professional property appraisal.
