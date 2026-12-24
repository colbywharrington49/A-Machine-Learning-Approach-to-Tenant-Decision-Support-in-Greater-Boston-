A Machine Learning Approach to Tenant Decision-Support in Greater Boston
Author: Colby Harrington

TO REPRODUCE THE MODELING ONLY: put boston_zillow_enriched.csv and rent_utils.py next to Part2NeuralNetwork.ipynb and run it.

EXPECTED TEST RESULTS (N = 805, random seed 42, scikit-learn 1.9.1)
  Ridge 556.6 MAE / 11.12% MdAPE / R2 0.690 | Random Forest 465.0 / 9.25% / 0.779 | Neural net (10-seed MLP) 488.7 / 9.72% / 0.759
  Gradient boosting (reference) 468.4 / 9.26% / 0.765

MODEL ARTIFACT (boston_rent_feedforward_nn.joblib): dict with the preprocessing pipeline, 10 trained MLPs, smearing factor and
conformal quantiles. Needs rent_utils.py importable.  log_rent = mean(m.predict(art["pipeline"].matrix(X_raw)) for m in art["nn_models"]);
rent = exp(log_rent) * art["smearing"].

ENVIRONMENT: Python 3.12; pandas, numpy, scikit-learn 1.9.1, scipy, pyshp, requests, joblib, jupyter.

