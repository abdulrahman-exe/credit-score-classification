import numpy as np
import pandas as pd
import re
from sklearn.base import BaseEstimator, TransformerMixin
import logging

logger = logging.getLogger(__name__)

class NumericCleaner(BaseEstimator, TransformerMixin):
    """
    Ensures numeric columns are properly typed and cleaned.
    Handles edge cases like strings with underscores, special characters.
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_cleaned = X.copy()
        if isinstance(X_cleaned, pd.DataFrame):
            for col in X_cleaned.columns:
                if X_cleaned[col].dtype == 'object':
                    # Strip underscores and special chars, convert to numeric
                    X_cleaned[col] = X_cleaned[col].astype(str).str.replace('_', '', regex=False)
                    X_cleaned[col] = X_cleaned[col].str.replace(r'[^\d\.\-]', '', regex=True)
                    X_cleaned[col] = pd.to_numeric(X_cleaned[col], errors='coerce')
        return X_cleaned


class OutlierClipper(BaseEstimator, TransformerMixin):
    """
    Clips extreme values at specified percentiles to reduce impact of outliers.
    """
    def __init__(self, lower_percentile=0.01, upper_percentile=0.99):
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile
        self.lower_limit_ = {}
        self.upper_limit_ = {}

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            for col in X.columns:
                if pd.api.types.is_numeric_dtype(X[col]):
                    self.lower_limit_[col] = X[col].quantile(self.lower_percentile)
                    self.upper_limit_[col] = X[col].quantile(self.upper_percentile)
        else:
            # Fallback for numpy arrays
            self.lower_limit_ = np.nanpercentile(X, self.lower_percentile * 100, axis=0)
            self.upper_limit_ = np.nanpercentile(X, self.upper_percentile * 100, axis=0)
        return self

    def transform(self, X):
        X_clipped = X.copy()
        if isinstance(X, pd.DataFrame):
            for col in self.lower_limit_:
                if col in X_clipped.columns:
                    X_clipped[col] = X_clipped[col].clip(
                        lower=self.lower_limit_[col], 
                        upper=self.upper_limit_[col]
                    )
        else:
            X_clipped = np.clip(X_clipped, self.lower_limit_, self.upper_limit_)
        return X_clipped


class GarbageCleaner(BaseEstimator, TransformerMixin):
    """
    Cleans categorical text columns by removing special characters,
    excessive underscores, and standardizing empty values.
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_cleaned = X.copy()
        if isinstance(X_cleaned, pd.DataFrame):
            for col in X_cleaned.columns:
                if X_cleaned[col].dtype == 'object':
                    # Convert to string first
                    X_cleaned[col] = X_cleaned[col].astype(str)
                    
                    # Remove leading/trailing underscores
                    X_cleaned[col] = X_cleaned[col].str.replace(r'^_+', '', regex=True)
                    X_cleaned[col] = X_cleaned[col].str.replace(r'_+$', '', regex=True)
                    
                    # Remove excessive whitespace
                    X_cleaned[col] = X_cleaned[col].str.strip()
                    
                    # Handle common null representations
                    X_cleaned[col] = X_cleaned[col].replace(['', 'nan', 'None', 'NA', 'N/A'], np.nan)
        return X_cleaned


class CreditHistoryConverter(BaseEstimator, TransformerMixin):
    """
    Converts Credit_History_Age from text format ('10 Years and 5 Months')
    to numeric months.
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def _extract_months(self, value):
        """Extract total months from text format."""
        if pd.isna(value):
            return np.nan
        
        value_str = str(value)
        years = months = 0
        
        # Extract years
        year_match = re.search(r'(\d+)\s*Year', value_str, re.IGNORECASE)
        if year_match:
            years = int(year_match.group(1))
        
        # Extract months
        month_match = re.search(r'(\d+)\s*Month', value_str, re.IGNORECASE)
        if month_match:
            months = int(month_match.group(1))
        
        total_months = years * 12 + months
        return total_months if total_months > 0 else np.nan

    def transform(self, X):
        X_converted = X.copy()
        if isinstance(X_converted, pd.DataFrame):
            for col in X_converted.columns:
                if 'credit_history' in col.lower() or 'history_age' in col.lower():
                    X_converted[col] = X_converted[col].apply(self._extract_months)
        return X_converted


class TypeOfLoanEncoder(BaseEstimator, TransformerMixin):
    """
    Encodes Type_of_Loan which can have multiple loans separated by commas.
    Creates binary features for common loan types.
    """
    def __init__(self):
        self.common_loans = []
        
    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame) and 'Type_of_Loan' in X.columns:
            # Find all unique loan types
            all_loans = set()
            for val in X['Type_of_Loan'].dropna():
                if isinstance(val, str):
                    loans = [loan.strip() for loan in val.split(',')]
                    all_loans.update(loans)
            
            # Keep most common loan types
            self.common_loans = sorted(list(all_loans))[:10]
            logger.info(f"Identified {len(self.common_loans)} common loan types")
        return self
    
    def transform(self, X):
        X_encoded = X.copy()
        if isinstance(X_encoded, pd.DataFrame) and 'Type_of_Loan' in X_encoded.columns:
            for loan_type in self.common_loans:
                col_name = f'has_{loan_type.replace(" ", "_")}'
                X_encoded[col_name] = X_encoded['Type_of_Loan'].apply(
                    lambda x: 1 if isinstance(x, str) and loan_type in x else 0
                )
            # Drop original column
            X_encoded = X_encoded.drop(columns=['Type_of_Loan'])
        return X_encoded
