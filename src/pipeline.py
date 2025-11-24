from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from src.config import (
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, ENGINEERED_FEATURES,
    HYPERPARAMETER_GRIDS, CV_FOLDS, RANDOM_STATE
)
from src.preprocessing import (
    NumericCleaner, OutlierClipper, GarbageCleaner, 
    CreditHistoryConverter, TypeOfLoanEncoder
)
from src.feature_engineering import get_feature_engineering_pipeline
import logging

logger = logging.getLogger(__name__)


def get_training_pipeline(model_type='xgboost', use_feature_engineering=True, **model_params):
    """
    Builds the complete ML pipeline from raw data to predictions.
    
    Parameters:
        model_type: One of 'logistic', 'random_forest', 'xgboost', 
                    'lightgbm', 'catboost', 'gradient_boosting'
        use_feature_engineering: Whether to apply custom feature creation
        **model_params: Additional parameters passed to the classifier
    """
    
    numeric_transformer = Pipeline(steps=[
        ('cleaner', NumericCleaner()),
        ('imputer', SimpleImputer(strategy='median')),
        ('clipper', OutlierClipper(lower_percentile=0.01, upper_percentile=0.99)),
        ('scaler', RobustScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('credit_history', CreditHistoryConverter()),
        ('cleaner', GarbageCleaner()),
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    numeric_features_list = NUMERIC_FEATURES.copy()
    categorical_features_list = [f for f in CATEGORICAL_FEATURES if f != 'Type_of_Loan']
    
    if use_feature_engineering:
        numeric_features_list.extend(ENGINEERED_FEATURES)
    
    if 'Credit_History_Age' in categorical_features_list:
        categorical_features_list.remove('Credit_History_Age')
        if 'Credit_History_Age' not in numeric_features_list:
            numeric_features_list.append('Credit_History_Age')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features_list),
            ('cat', categorical_transformer, categorical_features_list)
        ],
        remainder='drop'
    )

    classifier = _get_classifier(model_type, **model_params)

    if use_feature_engineering:
        pipeline = Pipeline(steps=[
            ('feature_engineering', get_feature_engineering_pipeline()),
            ('preprocessor', preprocessor),
            ('classifier', classifier)
        ])
    else:
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', classifier)
        ])

    logger.info(f"Built pipeline: {model_type} | Features: {len(numeric_features_list)} numeric, {len(categorical_features_list)} categorical")
    
    return pipeline


def _get_classifier(model_type, **params):
    """Returns the appropriate classifier based on model type."""
    
    defaults = {'random_state': RANDOM_STATE}
    
    if model_type == 'logistic':
        defaults.update({'max_iter': 1000, 'C': 1.0, 'solver': 'lbfgs'})
        defaults.update(params)
        return LogisticRegression(**defaults)
    
    elif model_type == 'random_forest':
        defaults.update({
            'n_estimators': 300,
            'max_depth': 20,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 'sqrt',
            'bootstrap': True,
            'n_jobs': -1
        })
        defaults.update(params)
        return RandomForestClassifier(**defaults)
    
    elif model_type == 'xgboost':
        defaults.update({
            'n_estimators': 300,
            'learning_rate': 0.1,
            'max_depth': 8,
            'min_child_weight': 1,
            'subsample': 0.9,
            'colsample_bytree': 0.9,
            'gamma': 0.2,
            'reg_alpha': 0.05,
            'reg_lambda': 1.5,
            'scale_pos_weight': 1,
            'eval_metric': 'mlogloss',
            'n_jobs': -1
        })
        defaults.update(params)
        return XGBClassifier(**defaults)
    
    elif model_type == 'lightgbm':
        defaults.update({
            'n_estimators': 150,
            'learning_rate': 0.04,
            'num_leaves': 25,
            'max_depth': 6,
            'min_child_samples': 25,
            'n_jobs': -1,
            'verbose': -1
        })
        defaults.update(params)
        return LGBMClassifier(**defaults)
    
    elif model_type == 'catboost':
        defaults = {
            'iterations': 150,
            'learning_rate': 0.04,
            'depth': 5,
            'l2_leaf_reg': 4,
            'random_seed': RANDOM_STATE,
            'verbose': False
        }
        defaults.update(params)
        return CatBoostClassifier(**defaults)
    
    elif model_type == 'gradient_boosting':
        defaults.update({
            'n_estimators': 200,
            'learning_rate': 0.05,
            'max_depth': 6,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'subsample': 0.8
        })
        defaults.update(params)
        return GradientBoostingClassifier(**defaults)
    
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def tune_hyperparameters(pipeline, X, y, model_type, cv=None, n_iter=20):
    """
    Optimizes model hyperparameters using randomized search.
    
    Parameters:
        pipeline: The pipeline to tune
        X, y: Training data
        model_type: Type of model being tuned
        cv: Cross-validation strategy (defaults to CV_FOLDS)
        n_iter: Number of parameter combinations to try
    
    Returns:
        Tuned pipeline and best parameters found
    """
    if cv is None:
        cv = CV_FOLDS
    
    if model_type not in HYPERPARAMETER_GRIDS:
        logger.warning(f"No hyperparameter grid defined for {model_type}, skipping tuning")
        pipeline.fit(X, y)
        return pipeline, {}
    
    param_grid = HYPERPARAMETER_GRIDS[model_type]
    
    logger.info(f"Starting hyperparameter tuning for {model_type} with {n_iter} iterations...")
    
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1
    )
    
    search.fit(X, y)
    
    logger.info(f"Best score: {search.best_score_:.4f}")
    logger.info(f"Best params: {search.best_params_}")
    
    return search.best_estimator_, search.best_params_


def get_all_models(use_feature_engineering=True):
    """
    Returns a dictionary of all available model pipelines.
    Useful for batch comparison experiments.
    """
    from src.config import MODEL_TYPES
    
    models = {}
    for model_type in MODEL_TYPES:
        try:
            models[model_type] = get_training_pipeline(
                model_type=model_type,
                use_feature_engineering=use_feature_engineering
            )
        except Exception as e:
            logger.error(f"Failed to create {model_type} pipeline: {e}")
    
    return models


def get_feature_names(pipeline):
    """
    Extracts feature names from a fitted pipeline.
    Essential for interpreting feature importance.
    """
    try:
        if 'feature_engineering' in pipeline.named_steps:
            preprocessor = pipeline.named_steps['preprocessor']
        else:
            preprocessor = pipeline.named_steps['preprocessor']
        
        numeric_features = preprocessor.transformers_[0][2]
        
        cat_transformer = preprocessor.transformers_[1][1]
        if hasattr(cat_transformer, 'named_steps') and 'onehot' in cat_transformer.named_steps:
            cat_features_raw = preprocessor.transformers_[1][2]
            cat_features = cat_transformer.named_steps['onehot'].get_feature_names_out(cat_features_raw)
        else:
            cat_features = preprocessor.transformers_[1][2]
        
        all_features = list(numeric_features) + list(cat_features)
        return all_features
    except Exception as e:
        logger.error(f"Failed to extract feature names: {e}")
        return None

