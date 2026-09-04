# Table_4.2: Overall model performance on the held-out test set, with and without SMOTE

| Model | Resampling | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | None | 0.652 | 0.575 | 0.557 | 0.559 | 0.773 |
| Logistic Regression | SMOTE | 0.628 | 0.584 | 0.58 | 0.578 | 0.772 |
| Decision Tree | None | 0.633 | 0.566 | 0.538 | 0.543 | 0.741 |
| Decision Tree | SMOTE | 0.612 | 0.574 | 0.549 | 0.552 | 0.736 |
| Random Forest | None | 0.655 | 0.594 | 0.558 | 0.564 | 0.783 |
| Random Forest | SMOTE | 0.654 | 0.617 | 0.585 | 0.59 | 0.787 |
| XGBoost | None | 0.648 | 0.581 | 0.564 | 0.568 | 0.783 |
| XGBoost | SMOTE | 0.65 | 0.586 | 0.57 | 0.574 | 0.785 |
| LightGBM | None | 0.65 | 0.589 | 0.571 | 0.576 | 0.778 |
| LightGBM | SMOTE | 0.649 | 0.58 | 0.567 | 0.57 | 0.783 |
