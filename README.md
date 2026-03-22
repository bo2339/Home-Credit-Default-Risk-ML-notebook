# COMSW 4995 - Applied Machine Learning: Homework 2

## Home Credit Default Risk Prediction: From Trees to Neural Networks

This project compares two modeling approaches — **XGBoost (GBDT)** and **Multi-Layer Perceptron (MLP)** — for predicting loan default risk using the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset.

### Project Structure

```
hw2/
├── hw2.ipynb              # Main notebook (data prep, training, evaluation)
├── report.md              # Written report (introduction, methods, results, discussion)
├── input/                 # Raw data files (application_train/test, bureau, etc.)
├── m_train_small.csv      # Processed training set (346 features after selection)
├── m_test_small.csv       # Processed test set for submission
├── mlp_train.csv          # Imputed + scaled training set for MLP
├── mlp_val.csv            # Imputed + scaled validation set for MLP
├── mlp_test.csv           # Imputed + scaled test set for MLP
├── mlp_submit.csv         # Imputed + scaled submission set for MLP
└── img/                   # Exported visualization images
```

### Pipeline Overview

1. **Data Preparation**: Label/one-hot encoding, polynomial features (degree 3), domain knowledge ratios, multi-table aggregation, collinear removal, LightGBM feature selection (top 95% cumulative importance → 346 features), 70/15/15 stratified split.

2. **XGBoost**: Trained with `scale_pos_weight` for class imbalance, learning rate comparison (0.01/0.1/0.3), `validation_curve` for max_depth, `RandomizedSearchCV` (50 iterations, 3-fold CV) over 9 hyperparameters. Final model retrained on full training set.

3. **MLP**: Median imputation + mixed scaling (MinMaxScaler/StandardScaler). Explored `hidden_layer_sizes`, `activation`, `learning_rate_init`, and `max_iter` with early stopping.

4. **Comparison**: Side-by-side metrics (Accuracy, Precision, Recall, F1, ROC-AUC, AUC-PR), confusion matrices, overlaid ROC/PR curves, training dynamics, and training time.

### How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm scipy
```

Open `hw2.ipynb` and run all cells in order. The notebook expects raw data files in the `input/` directory.

### Key Results

| Model | Test ROC-AUC |
|---|---|
| XGBoost (RandomizedSearchCV-tuned) | 0.7822 |
| MLP (best config: 64 units, tanh, lr=0.001) | 0.7675 |
