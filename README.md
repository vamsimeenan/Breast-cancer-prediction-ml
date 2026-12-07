# Breast Cancer Prediction using Machine Learning

An end-to-end ML project that predicts whether a breast tumor is **malignant or benign** from 30 diagnostic measurements (Wisconsin Breast Cancer dataset, 569 samples).

## Highlights
- Compared 3 models (Logistic Regression, Random Forest, Gradient Boosting) with 5-fold cross-validation
- Tuned a Random Forest with `GridSearchCV`
- Stratified train/test split to handle class imbalance
- Evaluation with accuracy, precision, recall, F1, ROC-AUC, confusion matrix
- Feature importance analysis for interpretability
- Saved model + CLI for predictions

## Results (held-out test set, 20%)
| Metric | Score |
|---|---|
| Accuracy | 95.6% |
| Precision | 95.9% |
| Recall | 97.2% |
| F1-score | 96.6% |
| ROC-AUC | 99.3% |

Cross-validated ROC-AUC (training set): Logistic Regression 0.994, Gradient Boosting 0.988, Random Forest 0.987. Random Forest was tuned for its built-in feature importances.

![Confusion Matrix](reports/confusion_matrix.png)
![Feature Importance](reports/feature_importance.png)

## Tech Stack
Python, pandas, NumPy, scikit-learn, matplotlib, joblib

## Project Structure
```
├── src/train.py        # model comparison, tuning, evaluation, plots, saving
├── src/predict.py      # load model and predict
├── models/model.joblib # trained model
├── reports/            # metrics.json and plots
└── requirements.txt
```

## How to Run
```bash
git clone https://github.com/vamsimeenan/Breast-cancer-prediction-ml.git
cd Breast-cancer-prediction-ml
pip install -r requirements.txt
python src/train.py      # trains and saves model + reports
python src/predict.py    # demo prediction
```

## Future Improvements
- Deploy as a Streamlit/Flask web app
- Add SHAP explanations
- Try neural networks and compare

## Disclaimer
Educational project only, not for medical use.

## Author
**vamsimeenan**  
NIT Andhra Pradesh  
Email: vamsimeenanravuri@gmail.com  
GitHub: https://github.com/vamsimeenan
