# Loan Default Risk Predictor

Predicts the risk that a loan applicant will have repayment difficulties.

**Live app:** https://aditya-loan-predictor.streamlit.app/

## Data
Kaggle Home Credit Default Risk, `application_train.csv`: 307,511 applications,
about 8% with repayment difficulties. The data is not included in this repo.

## Approach
- Selected 15 input columns
- Fixed the 365243 placeholder in `DAYS_EMPLOYED`
- Added ratio features (e.g. credit / income)
- Tuned XGBoost with randomized search and cross-validation
- Explained predictions with SHAP

## Model comparison (test ROC-AUC, before ratio features)
| Model | ROC-AUC |
|---|---|
| Decision Tree | 0.723 |
| Logistic Regression | 0.741 |
| Random Forest | 0.748 |
| Gradient Boosting | 0.750 |
| XGBoost | 0.756 |

## Final results (XGBoost with ratio features)
- Cross-validation ROC-AUC: 0.761
- Test ROC-AUC: 0.766
- At threshold 0.625: recall 0.50, precision 0.23

## Limitations
- The test set was also used to compare models, so the test score may be slightly optimistic.
- The model uses gender, which raises fairness concerns for real lending.
- The risk score is not a calibrated probability.

This is a learning project, not for real lending decisions.
