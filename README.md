# Credit Card Fraud Detection

The goal of this project is to accurately detect fraudulent credit card transactions. By analyzing historical data, the machine learning model should identify legitimate versus fraudulent credit card activity. The project will help financial institutions catch fraudulent transactions early. It compares Logistic Regression, Decision Tree, and Random Forest models. Hyperparameter tuning is based on validation average precision and decision threshold selection is based on validation f1 score.

## Dataset

The dataset is provided by Kaggle: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data>. Kaggle lists the database license as Open Database and the contents license as Database Contents.

This repository does not include the dataset. Download `creditcard.csv` from the Kaggle page and place it at the path set by `DATA_PATH` in the notebook. You may need to update the file path `DATA_PATH` is being set to in the notebook, based on your local directory setup and naming conventions.

The target is `Class` (1 = fraud, 0 = legitimate). Inputs are `Time`, `Amount`, and anonymized `V1` through `V28`.

## Run

Install dependencies, open `credit_card_fraud_detection.ipynb` in Jupyter, and run all cells. Results and labeled figures are stored in the `results/` directory.

```bash
python -m pip install -r requirements.txt
jupyter lab
```

## Method summary

- Stratified 70/15/15 train/validation/test split with seed 42.
- Logistic Regression, Decision Tree, and Random Forest with class weighting.
- Validation Average Precision selects each model's hyperparameters.
- Validation F1 selects its decision threshold.
- Final metrics are computed on test split: AP (Average Precision), precision, recall, and F1.
- Outputs include the data exploration figure, validation tuning table, model comparison table, test Precision-Recall curves, and test confusion matrices for all three models.
