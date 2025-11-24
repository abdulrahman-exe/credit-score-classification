import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FinancialRatioCreator(BaseEstimator, TransformerMixin):
    """
    Generates financial health indicators commonly used in credit risk assessment.
    Ratios help normalize borrower profiles across different income levels.
    """
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_new = X.copy()
        
        if 'Outstanding_Debt' in X_new.columns and 'Annual_Income' in X_new.columns:
            debt = pd.to_numeric(X_new['Outstanding_Debt'], errors='coerce').fillna(0)
            income = pd.to_numeric(X_new['Annual_Income'], errors='coerce').fillna(1)
            
            X_new['debt_to_income_ratio'] = np.where(
                income > 0,
                debt / income,
                0
            )
        
        if 'Num_of_Loan' in X_new.columns and 'Num_Bank_Accounts' in X_new.columns:
            loans = pd.to_numeric(X_new['Num_of_Loan'], errors='coerce').fillna(0)
            accounts = pd.to_numeric(X_new['Num_Bank_Accounts'], errors='coerce').fillna(1)
            
            X_new['loan_to_account_ratio'] = np.where(
                accounts > 0,
                loans / accounts,
                0
            )
        
        if 'Total_EMI_per_month' in X_new.columns and 'Monthly_Inhand_Salary' in X_new.columns:
            emi = pd.to_numeric(X_new['Total_EMI_per_month'], errors='coerce').fillna(0)
            salary = pd.to_numeric(X_new['Monthly_Inhand_Salary'], errors='coerce').fillna(1)
            
            X_new['emi_to_salary_ratio'] = np.where(
                salary > 0,
                emi / salary,
                0
            )
        
        return X_new


class CreditBehaviorScorer(BaseEstimator, TransformerMixin):
    """
    Combines multiple payment behavior signals into composite scores.
    Higher scores indicate better payment discipline.
    """
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_new = X.copy()
        
        if 'Num_of_Delayed_Payment' in X_new.columns and 'Delay_from_due_date' in X_new.columns:
            delayed_pmts = pd.to_numeric(X_new['Num_of_Delayed_Payment'], errors='coerce').fillna(0)
            delay_days = pd.to_numeric(X_new['Delay_from_due_date'], errors='coerce').fillna(0)
            
            X_new['payment_reliability_score'] = 100 - np.minimum(
                delayed_pmts * 5 + delay_days * 0.5, 100
            )
        
        if 'Credit_Utilization_Ratio' in X_new.columns:
            util_ratio = pd.to_numeric(X_new['Credit_Utilization_Ratio'], errors='coerce').fillna(0)
            
            X_new['utilization_category'] = pd.cut(
                util_ratio,
                bins=[-np.inf, 30, 70, np.inf],
                labels=[0, 1, 2]
            ).astype(float)
        
        return X_new


class InteractionFeatureCreator(BaseEstimator, TransformerMixin):
    """
    Creates interaction terms between demographic and financial attributes.
    These capture non-linear relationships between borrower characteristics.
    """
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_new = X.copy()
        
        if 'Age' in X_new.columns and 'Annual_Income' in X_new.columns:
            age = pd.to_numeric(X_new['Age'], errors='coerce')
            age = age.fillna(age.median())
            
            income = pd.to_numeric(X_new['Annual_Income'], errors='coerce')
            income = income.fillna(income.median())
            
            X_new['age_income_interaction'] = np.log1p(age) * np.log1p(income)
        
        if 'Num_Credit_Card' in X_new.columns and 'Credit_Utilization_Ratio' in X_new.columns:
            cards = pd.to_numeric(X_new['Num_Credit_Card'], errors='coerce').fillna(0)
            util = pd.to_numeric(X_new['Credit_Utilization_Ratio'], errors='coerce').fillna(0)
            
            X_new['credit_capacity_index'] = cards * (100 - util) / 100
        
        return X_new


class CreditAgeNormalizer(BaseEstimator, TransformerMixin):
    """
    Normalizes credit history by age to account for younger borrowers
    who haven't had time to build extensive credit history.
    """
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_new = X.copy()
        
        if 'Credit_History_Age' in X_new.columns and 'Age' in X_new.columns:
            credit_age = pd.to_numeric(X_new['Credit_History_Age'], errors='coerce').fillna(0)
            borrower_age = pd.to_numeric(X_new['Age'], errors='coerce')
            borrower_age = borrower_age.fillna(borrower_age.median())
            
            X_new['credit_maturity_ratio'] = np.where(
                borrower_age > 18,
                credit_age / ((borrower_age - 18) * 12),
                0
            )
            X_new['credit_maturity_ratio'] = np.minimum(X_new['credit_maturity_ratio'], 1.0)
        
        return X_new


def get_feature_engineering_pipeline():
    """
    Constructs the complete feature engineering pipeline.
    Applied before preprocessing to create domain-specific predictors.
    """
    from sklearn.pipeline import Pipeline
    
    return Pipeline([
        ('financial_ratios', FinancialRatioCreator()),
        ('credit_behavior', CreditBehaviorScorer()),
        ('interactions', InteractionFeatureCreator()),
        ('credit_age_norm', CreditAgeNormalizer())
    ])
