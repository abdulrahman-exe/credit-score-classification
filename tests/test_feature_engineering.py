import pytest
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline

from src.feature_engineering import (
    FinancialRatioCreator, CreditBehaviorScorer,
    InteractionFeatureCreator, CreditAgeNormalizer,
    get_feature_engineering_pipeline
)


@pytest.fixture
def sample_data():
    """Create sample data for testing"""
    return pd.DataFrame({
        'Age': [25, 35, 45, 55],
        'Annual_Income': [50000, 75000, 100000, 125000],
        'Monthly_Inhand_Salary': [4000, 6000, 8000, 10000],
        'Outstanding_Debt': [10000, 15000, 20000, 25000],
        'Num_Bank_Accounts': [2, 3, 4, 5],
        'Num_of_Loan': [1, 2, 3, 4],
        'Total_EMI_per_month': [500, 750, 1000, 1250],
        'Credit_Utilization_Ratio': [25, 50, 75, 90],
        'Num_of_Delayed_Payment': [0, 2, 5, 10],
        'Delay_from_due_date': [0, 5, 15, 30],
        'Num_Credit_Card': [2, 3, 4, 5],
        'Credit_History_Age': [24, 60, 120, 180]
    })


class TestFinancialRatioCreator:
    
    def test_debt_to_income_ratio(self, sample_data):
        transformer = FinancialRatioCreator()
        result = transformer.fit_transform(sample_data)
        
        assert 'debt_to_income_ratio' in result.columns
        expected = sample_data['Outstanding_Debt'] / sample_data['Annual_Income']
        pd.testing.assert_series_equal(
            result['debt_to_income_ratio'], expected, check_names=False
        )
    
    def test_loan_to_account_ratio(self, sample_data):
        transformer = FinancialRatioCreator()
        result = transformer.fit_transform(sample_data)
        
        assert 'loan_to_account_ratio' in result.columns
        expected = sample_data['Num_of_Loan'] / sample_data['Num_Bank_Accounts']
        pd.testing.assert_series_equal(
            result['loan_to_account_ratio'], expected, check_names=False
        )
    
    def test_emi_to_salary_ratio(self, sample_data):
        transformer = FinancialRatioCreator()
        result = transformer.fit_transform(sample_data)
        
        assert 'emi_to_salary_ratio' in result.columns
        expected = sample_data['Total_EMI_per_month'] / sample_data['Monthly_Inhand_Salary']
        pd.testing.assert_series_equal(
            result['emi_to_salary_ratio'], expected, check_names=False
        )
    
    def test_handles_zero_division(self):
        data = pd.DataFrame({
            'Outstanding_Debt': [1000],
            'Annual_Income': [0],
            'Num_of_Loan': [2],
            'Num_Bank_Accounts': [0],
            'Total_EMI_per_month': [500],
            'Monthly_Inhand_Salary': [0]
        })
        
        transformer = FinancialRatioCreator()
        result = transformer.fit_transform(data)
        
        assert result['debt_to_income_ratio'].iloc[0] == 0
        assert result['loan_to_account_ratio'].iloc[0] == 0
        assert result['emi_to_salary_ratio'].iloc[0] == 0


class TestCreditBehaviorScorer:
    
    def test_payment_reliability_score(self, sample_data):
        transformer = CreditBehaviorScorer()
        result = transformer.fit_transform(sample_data)
        
        assert 'payment_reliability_score' in result.columns
        assert all(result['payment_reliability_score'] >= 0)
        assert all(result['payment_reliability_score'] <= 100)
    
    def test_utilization_category(self, sample_data):
        transformer = CreditBehaviorScorer()
        result = transformer.fit_transform(sample_data)
        
        assert 'utilization_category' in result.columns
        assert all(result['utilization_category'].isin([0, 1, 2]))
    
    def test_handles_missing_values(self):
        data = pd.DataFrame({
            'Num_of_Delayed_Payment': [np.nan, 5, 10],
            'Delay_from_due_date': [np.nan, 10, 20],
            'Credit_Utilization_Ratio': [np.nan, 50, 75]
        })
        
        transformer = CreditBehaviorScorer()
        result = transformer.fit_transform(data)
        
        assert 'payment_reliability_score' in result.columns
        assert 'utilization_category' in result.columns


class TestInteractionFeatureCreator:
    
    def test_age_income_interaction(self, sample_data):
        transformer = InteractionFeatureCreator()
        result = transformer.fit_transform(sample_data)
        
        assert 'age_income_interaction' in result.columns
        assert all(result['age_income_interaction'] > 0)
    
    def test_credit_capacity_index(self, sample_data):
        transformer = InteractionFeatureCreator()
        result = transformer.fit_transform(sample_data)
        
        assert 'credit_capacity_index' in result.columns
        assert all(result['credit_capacity_index'] >= 0)


class TestCreditAgeNormalizer:
    
    def test_credit_maturity_ratio(self, sample_data):
        transformer = CreditAgeNormalizer()
        result = transformer.fit_transform(sample_data)
        
        assert 'credit_maturity_ratio' in result.columns
        assert all(result['credit_maturity_ratio'] >= 0)
        assert all(result['credit_maturity_ratio'] <= 1.0)
    
    def test_young_borrower_handling(self):
        data = pd.DataFrame({
            'Age': [20, 25, 30],
            'Credit_History_Age': [12, 36, 60]
        })
        
        transformer = CreditAgeNormalizer()
        result = transformer.fit_transform(data)
        
        assert 'credit_maturity_ratio' in result.columns


class TestFeatureEngineeringPipeline:
    
    def test_pipeline_creation(self):
        pipeline = get_feature_engineering_pipeline()
        
        assert isinstance(pipeline, Pipeline)
        assert len(pipeline.steps) == 4
    
    def test_pipeline_transform(self, sample_data):
        pipeline = get_feature_engineering_pipeline()
        result = pipeline.fit_transform(sample_data)
        
        expected_columns = [
            'debt_to_income_ratio', 'loan_to_account_ratio',
            'emi_to_salary_ratio', 'payment_reliability_score',
            'utilization_category', 'age_income_interaction',
            'credit_capacity_index', 'credit_maturity_ratio'
        ]
        
        for col in expected_columns:
            assert col in result.columns
    
    def test_pipeline_preserves_original_columns(self, sample_data):
        pipeline = get_feature_engineering_pipeline()
        result = pipeline.fit_transform(sample_data)
        
        for col in sample_data.columns:
            assert col in result.columns
