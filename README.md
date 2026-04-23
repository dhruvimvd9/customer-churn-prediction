# Customer Churn Prediction

A Machine Learning project to predict whether a telecom customer will churn,
built as part of **Kaggle Playground Series S6E3**.

---

## Overview

Trained and compared multiple classification models on ~600k rows of telecom
customer data. Engineered a custom feature (`No_Service_Count`) based on
service adoption patterns, handled class imbalance, and achieved a final
Kaggle score of **0.836 ROC-AUC**.

---

## Dataset

[Kaggle Playground Series S6E3 - Predict Customer Churn](https://www.kaggle.com/competitions/playground-series-s6e3/)

---

## Files

| File | Description |
|------|--------------|
| `Notebook/customer_churn_prediction.ipynb` | Main Jupyter Notebook |
| `Notebook/playground-series-s6e3` | Dataset used for training and testing |
| `artifacts/` | Directory containing the saved model and scaler (optional) |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |

---

## Workflow

1. **EDA** — Visualized feature distributions, class imbalance, and
   relationships with churn using histplots, boxplots, and KDE plots
2. **Feature Engineering** — Created `No_Service_Count` to capture customers
   with no add-on services, validated with groupby analysis
3. **Preprocessing** — StandardScaler for numerical features, OneHotEncoder
   for categorical features, fit only on training data to prevent leakage
4. **Modeling** — Trained and compared 5 models with hyperparameter tuning
   via RandomizedSearchCV + Stratified K-Fold
5. **Evaluation** — ROC-AUC, Recall, F1, Accuracy, ROC curve comparison,
   and XGBoost feature importance

---

## Results

| Model | ROC-AUC | Recall |
|-------|---------|--------|
| Logistic Regression | 0.9077 | 0.8767 |
| Decision Tree | 0.9080 | 0.8743 |
| Random Forest | 0.9106 | 0.8798 |
| XGBoost | 0.9140 | 0.8804 |
| **Voting Ensemble** | **0.9141** | **0.8809** |

**Kaggle Public Score: 0.83290 | Private Score: 0.83608**

---

## Technologies

`Python` `Scikit-learn` `XGBoost` `Pandas` `NumPy` `Matplotlib` `Seaborn` `Joblib`

---

## Conclusion

- Voting Ensemble (LR + RF + XGBoost) achieved the best performance
- `tenure`, `Contract type`, and `InternetService` were the strongest
  churn predictors
- `No_Service_Count` appeared as a decision node in the Decision Tree,
  confirming its predictive value
- Public and private leaderboard scores are close, indicating good
  generalization

---

## Author

**Dhruvi Mevada**  
📫 [Connect on LinkedIn](https://www.linkedin.com/in/dhruvi-mevada)  
💻 [View my GitHub Profile](https://github.com/dhruvimvd9)