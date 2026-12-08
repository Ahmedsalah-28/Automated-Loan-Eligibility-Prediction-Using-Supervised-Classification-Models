# Automated Loan Eligibility Prediction Using Supervised Classification Models

A machine learning project that predicts whether a loan application will be approved from the applicant's financial, demographic and credit-history attributes. Five supervised classifiers are trained, tuned and compared, and the best one is deployed in an interactive **Streamlit** web app that returns an approval decision and probability for a new applicant.

> Machine Learning course project, supervised by Dr. Shahira.

## Highlights

- **Dataset:** Realistic Loan Approval Dataset (US & Canada), 50,000 applicants and 18 predictors, with no missing values or duplicates.
- **Models compared:** Logistic Regression, K-Nearest Neighbours, SVM (RBF kernel), Decision Tree and Random Forest.
- **Leakage-free protocol:** stratified 80/20 train-test split, scaling fitted on the training set only, hyper-parameters chosen by stratified cross-validation on the training set, and the test set used once for the final evaluation.
- **Class imbalance:** class weights and SMOTE were tested. Neither gave a measurable gain on the mild 55/45 imbalance.
- **Best model:** Random Forest, accuracy **91.3%**, F1-score **0.921**, ROC-AUC **0.975**.
- **Key predictors:** credit score and debt-to-income ratio.

## Results (test set, 10,000 applications)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | **0.9129** | **0.9225** | 0.9190 | **0.9207** | **0.9751** |
| SVM (RBF) | 0.9098 | 0.9139 | 0.9232 | 0.9185 | 0.9743 |
| Decision Tree | 0.8898 | 0.9025 | 0.8966 | 0.8996 | 0.9579 |
| KNN (K = 21) | 0.8721 | 0.8479 | 0.9355 | 0.8895 | 0.9518 |
| Logistic Regression | 0.8628 | 0.8816 | 0.8672 | 0.8744 | 0.9445 |

## Project structure

```
ML-project/
├── data/Loan_approval_data_2025.csv        raw dataset
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb      EDA, encoding, split, scaling
│   ├── 02_baseline_models_logreg_knn.ipynb Logistic Regression, KNN
│   ├── 03_tree_models_dt_rf.ipynb          Decision Tree, Random Forest
│   └── 04_svm_tuning_and_comparison.ipynb  SVM, benchmark, imbalance study, export
├── models/                                 saved models, scaler, metrics
├── app.py                                  Streamlit application
└── requirements.txt
```

## Getting started

```bash
# 1. Clone the repository
git clone https://github.com/Ahmedsalah-28/Automated-Loan-Eligibility-Prediction-Using-Supervised-Classification-Models.git
cd Automated-Loan-Eligibility-Prediction-Using-Supervised-Classification-Models

# 2. Install the dependencies
pip install -r requirements.txt

# 3. Run notebooks 01 to 04 once (they create the data splits and the models)

# 4. Launch the web app
streamlit run app.py
```

## Web application

The app takes the 15 input values of an applicant (age, occupation status, years employed, annual income, savings, current debt, credit score, credit history years, prior defaults, delinquencies, derogatory marks, product type, loan intent, loan amount and interest rate). It reproduces exactly the same preprocessing used in training (derived ratios, one-hot encoding, scaling when the model needs it) and returns **Approved** or **Rejected** with the approval probability.



