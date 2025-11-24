import pytest
import pandas as pd
import numpy as np

@pytest.fixture
def dummy_data():
    """
    Generate realistic dummy credit score data for testing.
    Includes all required features with appropriate data types and ranges.
    """
    np.random.seed(42)
    n_samples = 100
    
    data = {
        # ID columns
        'ID': range(n_samples),
        'Customer_ID': [f'CUST_{i:05d}' for i in range(n_samples)],
        'Name': [f'Person_{i}' for i in range(n_samples)],
        'SSN': [f'{np.random.randint(100000000, 999999999)}' for _ in range(n_samples)],
        
        # Numeric features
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
        
        # Categorical features
        'Month': np.random.choice(['January', 'February', 'March', 'April', 'May', 'June'], n_samples),
        'Occupation': np.random.choice(['Teacher', 'Engineer', 'Doctor', 'Lawyer', 'Manager'], n_samples),
        'Type_of_Loan': np.random.choice(['Auto Loan', 'Personal Loan', 'Home Loan', 'Auto Loan, Personal Loan'], n_samples),
        'Credit_Mix': np.random.choice(['Good', 'Standard', 'Bad'], n_samples),
        'Credit_History_Age': [f'{np.random.randint(0, 30)} Years and {np.random.randint(0, 12)} Months' for _ in range(n_samples)],
        'Payment_of_Min_Amount': np.random.choice(['Yes', 'No', 'NM'], n_samples),
        'Payment_Behaviour': np.random.choice(['High_spent_Small_value_payments', 'Low_spent_Large_value_payments'], n_samples),
        
        # Target
        'Credit_Score': np.random.choice(['Good', 'Standard', 'Poor'], n_samples)
    }
    
    return pd.DataFrame(data)
