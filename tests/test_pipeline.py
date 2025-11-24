import pytest
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from src.data_manager import DataLoader
from src.pipeline import get_training_pipeline, get_all_models, tune_hyperparameters
from src.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, ID_COLUMNS, MODEL_TYPES

@pytest.fixture
def dummy_data():
    """Generate realistic dummy data for testing."""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'ID': range(n_samples),
        'Customer_ID': [f'CUST_{i:05d}' for i in range(n_samples)],
        'Name': [f'Person_{i}' for i in range(n_samples)],
        'SSN': [f'{np.random.randint(100000000, 999999999)}' for _ in range(n_samples)],
        
        'Age': np.random.randint(18, 80, n_samples),
        'Annual_Income': np.random.uniform(10000, 200000, n_samples),
        'Monthly_Inhand_Salary': np.random.uniform(1000, 15000, n_samples),
        'Num_Bank_Accounts': np.random.randint(1, 10, n_samples),
        'Num_Credit_Card': np.random.randint(0, 10, n_samples),
        'Interest_Rate': np.random.uniform(5, 30, n_samples),
        'Num_of_Loan': np.random.randint(0, 10, n_samples),
        'Delay_from_due_date': np.random.randint(0, 60, n_samples),
        'Num_of_Delayed_Payment': np.random.randint(0, 20, n_samples),
        'Changed_Credit_Limit': np.random.uniform(-1000, 5000, n_samples),
        'Num_Credit_Inquiries': np.random.randint(0, 15, n_samples),
        'Outstanding_Debt': np.random.uniform(0, 50000, n_samples),
        'Credit_Utilization_Ratio': np.random.uniform(0, 100, n_samples),
        'Total_EMI_per_month': np.random.uniform(0, 5000, n_samples),
        'Amount_invested_monthly': np.random.uniform(0, 10000, n_samples),
        'Monthly_Balance': np.random.uniform(-5000, 50000, n_samples),
        
        'Month': np.random.choice(['January', 'February', 'March', 'April', 'May', 'June'], n_samples),
        'Occupation': np.random.choice(['Teacher', 'Engineer', 'Doctor', 'Lawyer', 'Manager'], n_samples),
        'Type_of_Loan': np.random.choice(['Auto Loan', 'Personal Loan', 'Home Loan', 'Auto Loan, Personal Loan'], n_samples),
        'Credit_Mix': np.random.choice(['Good', 'Standard', 'Bad'], n_samples),
        'Credit_History_Age': [f'{np.random.randint(0, 30)} Years and {np.random.randint(0, 12)} Months' for _ in range(n_samples)],
        'Payment_of_Min_Amount': np.random.choice(['Yes', 'No', 'NM'], n_samples),
        'Payment_Behaviour': np.random.choice(['High_spent_Small_value_payments', 'Low_spent_Large_value_payments'], n_samples),
        
        'Credit_Score': np.random.choice(['Good', 'Standard', 'Poor'], n_samples)
    }
    
    return pd.DataFrame(data)


def test_data_loader_basic(dummy_data, tmp_path):
    """Test DataLoader can load and validate data."""
    temp_file = tmp_path / "test_data.csv"
    dummy_data.to_csv(temp_file, index=False)
    
    loader = DataLoader()
    loaded_data = loader.load_data(temp_file)
    
    assert loaded_data.shape == dummy_data.shape
    assert list(loaded_data.columns) == list(dummy_data.columns)


def test_data_preprocessing(dummy_data):
    """Test data preprocessing handles ID columns and feature types correctly."""
    loader = DataLoader()
    
    processed = loader.preprocess_data(
        dummy_data, 
        ID_COLUMNS, 
        NUMERIC_FEATURES, 
        CATEGORICAL_FEATURES
    )
    
    for id_col in ID_COLUMNS:
        assert id_col not in processed.columns
    
    assert pd.api.types.is_numeric_dtype(processed['Credit_History_Age'])


def test_schema_validation_failure(dummy_data):
    """Test schema validation catches missing columns."""
    loader = DataLoader()
    bad_data = dummy_data.drop(columns=[NUMERIC_FEATURES[0]]) 
    expected_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    
    with pytest.raises(ValueError, match="Schema validation failed"):
        loader.validate_schema(bad_data, expected_cols)


def test_pipeline_end_to_end(dummy_data):
    """Test complete pipeline from raw data to predictions."""
    loader = DataLoader()
    
    processed = loader.preprocess_data(
        dummy_data,
        ID_COLUMNS,
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )
    
    X = processed.drop(columns=['Credit_Score'])
    y = processed['Credit_Score']
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    pipeline = get_training_pipeline(model_type='xgboost')
    
    pipeline.fit(X, y_encoded)
    predictions = pipeline.predict(X)
    
    assert len(predictions) == len(X)
    assert all(pred in [0, 1, 2] for pred in predictions)


def test_all_model_types(dummy_data):
    """Test all model types work correctly."""
    loader = DataLoader()
    processed = loader.preprocess_data(
        dummy_data,
        ID_COLUMNS,
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )
    
    X = processed.drop(columns=['Credit_Score'])
    y = processed['Credit_Score']
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    for model_type in MODEL_TYPES:
        pipeline = get_training_pipeline(model_type=model_type, use_feature_engineering=True)
        pipeline.fit(X, y_encoded)
        predictions = pipeline.predict(X)
        
        assert len(predictions) == len(X)
        assert predictions.min() >= 0
        assert predictions.max() <= 2


def test_get_all_models():
    """Test get_all_models returns all model types."""
    models = get_all_models(use_feature_engineering=True)
    
    assert isinstance(models, dict)
    assert len(models) > 0
    
    for model_name, pipeline in models.items():
        assert hasattr(pipeline, 'fit')
        assert hasattr(pipeline, 'predict')


def test_hyperparameter_tuning(dummy_data):
    """Test hyperparameter tuning functionality."""
    loader = DataLoader()
    processed = loader.preprocess_data(
        dummy_data,
        ID_COLUMNS,
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )
    
    X = processed.drop(columns=['Credit_Score'])
    y = processed['Credit_Score']
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    pipeline = get_training_pipeline(model_type='random_forest', use_feature_engineering=False)
    
    tuned_pipeline, best_params = tune_hyperparameters(
        pipeline, X, y_encoded, 'random_forest', cv=2, n_iter=2
    )
    
    assert hasattr(tuned_pipeline, 'predict')
    assert isinstance(best_params, dict)


def test_feature_engineering_integration(dummy_data):
    """Test that feature engineering is properly integrated."""
    loader = DataLoader()
    processed = loader.preprocess_data(
        dummy_data,
        ID_COLUMNS,
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )
    
    X = processed.drop(columns=['Credit_Score'])
    y = processed['Credit_Score']
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    pipeline_with_fe = get_training_pipeline(model_type='xgboost', use_feature_engineering=True)
    pipeline_without_fe = get_training_pipeline(model_type='xgboost', use_feature_engineering=False)
    
    pipeline_with_fe.fit(X, y_encoded)
    pipeline_without_fe.fit(X, y_encoded)
    
    assert 'feature_engineering' in pipeline_with_fe.named_steps
    assert 'feature_engineering' not in pipeline_without_fe.named_steps

