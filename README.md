# Airline Booking Prediction

Predicting whether a customer completes a flight booking, using a Random Forest.
Built as part of the British Airways Data Science Job Simulation on Forage.

## Approach
- Removed 719 duplicate rows (49,281 rows remain)
- Added `total_extras` and `is_weekend` features
- Target-encoded route and booking origin inside each fold to avoid leakage
- Balanced class weights (only 15% of customers book)
- Evaluated with stratified 5-fold cross-validation
- Measured feature influence with permutation importance

## Results
| Metric | Score |
|---|---|
| ROC AUC | 0.80 |
| PR AUC | 0.38 |
| Recall | 71% |
| Precision | 32% |
| F1 | 0.44 |

The top 10% of customers by score booked at 44%, against a 15% average.

## Key findings
- Booking origin and route are by far the strongest predictors
- The engineered features added little (`is_weekend` added nothing)

## Limitations
- Low precision: about 2 in 3 predicted bookers do not book
- Better suited to ranking customers than to yes/no decisions

## Tools
Python, pandas, NumPy, scikit-learn, Matplotlib

## Data
The dataset is not included, as it is provided for Forage simulation use only.
