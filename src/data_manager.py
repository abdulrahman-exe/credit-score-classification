import logging
import pandas as pd
import numpy as np
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataLoader:
    """
    Handles loading, cleaning, and validation of credit score data.
    Implements defensive programming with extensive validation.
    """
    
    def __init__(self):
        self.raw_buffer = None
        self.cleaned_buffer = None
        
    def load_data(self, path):
        """Load raw data with basic validation."""
        try:
            path_obj = Path(path)
            assert path_obj.exists(), f"Data file not found: {path}"
            
            applicant_ledger = pd.read_csv(path)
            logger.info(f"Loaded {applicant_ledger.shape[0]} records with {applicant_ledger.shape[1]} columns from {path}")
            
            if applicant_ledger.shape[0] < 100:
                logger.warning(f"Suspiciously small dataset: {applicant_ledger.shape[0]} rows")
            
            self.raw_buffer = applicant_ledger.copy()
            return applicant_ledger
            
        except FileNotFoundError:
            logger.error(f"CRITICAL: File not found at {path}")
            raise
        except pd.errors.EmptyDataError:
            logger.error(f"CRITICAL: Empty file at {path}")
            raise
        except Exception as e:
            logger.error(f"Failed to load data: {str(e)}")
            raise

    def clean_numeric_garbage(self, series):
        """Remove non-numeric characters from numeric columns."""
        if series.dtype == 'object':
            # Remove underscores, extra spaces, and other garbage
            cleaned = series.astype(str).str.replace('_', '', regex=False)
            cleaned = cleaned.str.replace(r'[^\d\.\-]', '', regex=True)
            cleaned = cleaned.replace('', np.nan)
            return pd.to_numeric(cleaned, errors='coerce')
        return series
    
    def parse_credit_history_age(self, series):
        """Convert '10 Years and 5 Months' format to months."""
        def extract_months(value):
            if pd.isna(value) or value == '':
                return np.nan
            value = str(value)
            years = months = 0
            
            # Extract years
            year_match = re.search(r'(\d+)\s*Year', value, re.IGNORECASE)
            if year_match:
                years = int(year_match.group(1))
            
            # Extract months
            month_match = re.search(r'(\d+)\s*Month', value, re.IGNORECASE)
            if month_match:
                months = int(month_match.group(1))
            
            total_months = years * 12 + months
            return total_months if total_months > 0 else np.nan
        
        return series.apply(extract_months)
    
    def preprocess_data(self, df, id_columns, numeric_features, categorical_features):
        """
        Comprehensive preprocessing of credit data.
        Handles all data quality issues identified in the raw dataset.
        """
        logger.info("Starting data preprocessing...")
        cleaned_df = df.copy()
        
        # Drop ID columns to prevent data leakage
        for col in id_columns:
            if col in cleaned_df.columns:
                cleaned_df = cleaned_df.drop(columns=[col])
                logger.info(f"Dropped ID column: {col}")
        
        # Clean numeric features
        for col in numeric_features:
            if col in cleaned_df.columns:
                original_nulls = cleaned_df[col].isna().sum()
                cleaned_df[col] = self.clean_numeric_garbage(cleaned_df[col])
                new_nulls = cleaned_df[col].isna().sum()
                
                if new_nulls > original_nulls:
                    logger.warning(f"{col}: Created {new_nulls - original_nulls} additional nulls during cleaning")
        
        # Handle Credit_History_Age specially
        if 'Credit_History_Age' in cleaned_df.columns:
            cleaned_df['Credit_History_Age'] = self.parse_credit_history_age(cleaned_df['Credit_History_Age'])
            logger.info("Converted Credit_History_Age to numeric (months)")
        
        # Clean categorical features
        for col in categorical_features:
            if col in cleaned_df.columns and col != 'Credit_History_Age':
                # Remove special characters and excessive underscores
                cleaned_df[col] = cleaned_df[col].astype(str)
                cleaned_df[col] = cleaned_df[col].str.replace(r'_+$', '', regex=True)
                cleaned_df[col] = cleaned_df[col].str.replace(r'^_+', '', regex=True)
                cleaned_df[col] = cleaned_df[col].replace(['', 'nan'], np.nan)
        
        self.cleaned_buffer = cleaned_df
        logger.info(f"Preprocessing complete. Final shape: {cleaned_df.shape}")
        return cleaned_df
    
    def validate_schema(self, applicant_ledger, expected_cols):
        """Validate that dataframe contains required columns."""
        missing_cols = [col for col in expected_cols if col not in applicant_ledger.columns]
        
        if missing_cols:
            error_msg = f"Schema validation failed. Missing columns: {missing_cols}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        logger.info("Schema validation passed")
        return True
    
    def get_data_quality_report(self, df):
        """Generate comprehensive data quality report."""
        report = {
            'total_rows': len(df),
            'total_cols': len(df.columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
            'columns_with_nulls': {},
            'duplicate_rows': df.duplicated().sum()
        }
        
        for col in df.columns:
            null_count = df[col].isna().sum()
            if null_count > 0:
                report['columns_with_nulls'][col] = {
                    'count': null_count,
                    'percentage': (null_count / len(df)) * 100
                }
        
        return report
