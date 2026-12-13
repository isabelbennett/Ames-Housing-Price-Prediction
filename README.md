# Ames Housing Price Prediction

Graduate machine learning project | University of St. Thomas | Fall 2026

## Overview
Predict residential sale prices using multiple linear regression, LASSO and Ridge regression. This repository focuses on Isabel Bennett's individual contribution to Team 2's broader housing prediction project.

## Data and methods
The [Ames Housing dataset](https://jse.amstat.org/v19n3/decock/AmesHousing.txt), compiled by Dean De Cock, contains 2,930 sales from 2006–2010 and 82 original columns. The analysis used 247 encoded predictors, a log-transformed target, an 80/20 split (seed 42), and 10-fold cross-validation over 50 alpha values for each regularized model. Median imputation, scaling and one-hot encoding are fitted within model pipelines.

## Results
Original project run; dollar RMSE and R² on the held-out test set.

| Model | Test RMSE | Test R² |
|---|---:|---:|
| Multiple linear regression | $38,590.49 | 0.8143 |
| LASSO | $31,969.16 | 0.8725 |
| Ridge | $31,589.19 | 0.8755 |

Ridge achieved the best test performance among these three models. LASSO retained 115 of 247 predictors. Overall quality and living area were influential predictors; unusual properties remained difficult to predict. Coefficient effects are associations, not causal estimates.

## Run locally
Install dependencies with `pip install -r requirements.txt`, then open `ames_housing_regression.ipynb` in Jupyter and run from top to bottom. Internet access is needed to retrieve the dataset. The extracted notebook retains original saved results but has not been rerun independently; library versions and numerical results may vary.

## Contributions
Isabel Bennett: linear regression, LASSO, Ridge, hyperparameter tuning, evaluation, residual and influence diagnostics, coefficient analysis. Shared dataset definitions and preprocessing are adapted from Team 2's notebook, including Daniel Wang's preprocessing. The other team members' modeling sections are excluded.
