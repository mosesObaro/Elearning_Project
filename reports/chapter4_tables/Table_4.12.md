# Table_4.12: Computational benchmark across candidate models

| Model | Training Time (seconds) | Inference Latency (ms / 1k samples) | Peak Memory (MB) | Deployment Suitability |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.69 | 4.32 | 64.0 | Optimal for real-time edge & batch web inference |
| Decision Tree | 0.59 | 4.25 | 128.0 | Optimal for real-time edge & batch web inference |
| Random Forest | 2.86 | 44.11 | 128.0 | Optimal for real-time edge & batch web inference |
| XGBoost | 3.54 | 7.8 | 64.0 | Optimal for real-time edge & batch web inference |
| LightGBM | 6.22 | 14.98 | 64.0 | Optimal for real-time edge & batch web inference |
