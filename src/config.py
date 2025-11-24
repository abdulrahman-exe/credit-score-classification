import pathlib

# Project root
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DATA_PATH = DATA_DIR / "train.csv"
TEST_DATA_PATH = DATA_DIR / "test.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "credit_score_model.joblib"

# Ensure model directory exists
MODEL_DIR.mkdir(exist_ok=True)

# NOTE: ID columns excluded to prevent data leakage.
ID_COLUMNS = ["ID", "Customer_ID", "Name", "SSN"]
TARGET = "Credit_Score"

# Features identified from the dataset
NUMERIC_FEATURES = [
    "Age",
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Num_Credit_Inquiries",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    "Monthly_Balance",
]

CATEGORICAL_FEATURES = [
    "Month",
    "Occupation",
    "Type_of_Loan",
    "Credit_Mix",
    "Credit_History_Age",
    "Payment_of_Min_Amount",
    "Payment_Behaviour",
]

ENGINEERED_FEATURES = [
    "debt_to_income_ratio",
    "loan_to_account_ratio",
    "emi_to_salary_ratio",
    "payment_reliability_score",
    "utilization_category",
    "age_income_interaction",
    "credit_capacity_index",
    "credit_maturity_ratio"
]

MODEL_TYPES = [
    'logistic',
    'random_forest',
    'xgboost',
    'lightgbm',
    'catboost'
]

HYPERPARAMETER_GRIDS = {
    'random_forest': {
        'classifier__n_estimators': [100, 200, 300],
        'classifier__max_depth': [10, 15, 20, None],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4]
    },
    'xgboost': {
        'classifier__n_estimators': [100, 200, 300],
        'classifier__learning_rate': [0.01, 0.05, 0.1],
        'classifier__max_depth': [4, 6, 8],
        'classifier__min_child_weight': [1, 3, 5],
        'classifier__subsample': [0.7, 0.8, 0.9],
        'classifier__colsample_bytree': [0.7, 0.8, 0.9]
    },
    'lightgbm': {
        'classifier__n_estimators': [100, 200, 300],
        'classifier__learning_rate': [0.01, 0.05, 0.1],
        'classifier__num_leaves': [20, 31, 50],
        'classifier__max_depth': [5, 7, 10],
        'classifier__min_child_samples': [10, 20, 30]
    },
    'catboost': {
        'classifier__iterations': [100, 200, 300],
        'classifier__learning_rate': [0.01, 0.05, 0.1],
        'classifier__depth': [4, 6, 8],
        'classifier__l2_leaf_reg': [1, 3, 5]
    }
}

CV_FOLDS = 5
RANDOM_STATE = 42
