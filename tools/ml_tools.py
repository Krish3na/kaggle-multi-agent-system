"""
Machine Learning Tools

LangChain tools for model training and evaluation.
"""

import json
import pickle
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np
from langchain_core.tools import tool


@tool
def train_model_tool(
    data_path: str,
    target_column: str,
    model_type: str,
    model_params: str,
    output_path: str,
    id_column: Optional[str] = None
) -> str:
    """
    Train a machine learning model.
    
    Args:
        data_path: Path to training data
        target_column: Name of target column
        model_type: Type of model ('lightgbm', 'xgboost', 'catboost', 'random_forest', 'logistic')
        model_params: JSON string with model parameters
        output_path: Path to save trained model
        id_column: Name of ID column to exclude
        
    Returns:
        JSON string with training results
    """
    try:
        import lightgbm as lgb
        import xgboost as xgb
        from catboost import CatBoostClassifier, CatBoostRegressor
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.linear_model import LogisticRegression, Ridge
        
        # Load data
        df = pd.read_parquet(data_path) if Path(data_path).suffix == '.parquet' else pd.read_csv(data_path)
        
        # Prepare features and target
        if id_column is None:
            id_column = df.columns[0]
        
        feature_cols = [col for col in df.columns if col not in [id_column, target_column]]
        X = df[feature_cols]
        y = df[target_column]
        
        # Parse parameters
        params = json.loads(model_params) if model_params else {}
        
        # Determine problem type
        if y.nunique() < 20:
            problem_type = 'classification'
        else:
            problem_type = 'regression'
        
        # Initialize model
        if model_type == 'lightgbm':
            if problem_type == 'classification':
                model = lgb.LGBMClassifier(**params)
            else:
                model = lgb.LGBMRegressor(**params)
        elif model_type == 'xgboost':
            if problem_type == 'classification':
                model = xgb.XGBClassifier(**params)
            else:
                model = xgb.XGBRegressor(**params)
        elif model_type == 'catboost':
            if problem_type == 'classification':
                model = CatBoostClassifier(verbose=0, **params)
            else:
                model = CatBoostRegressor(verbose=0, **params)
        elif model_type == 'random_forest':
            if problem_type == 'classification':
                model = RandomForestClassifier(**params)
            else:
                model = RandomForestRegressor(**params)
        elif model_type == 'logistic':
            model = LogisticRegression(**params)
        elif model_type == 'ridge':
            model = Ridge(**params)
        else:
            return json.dumps({"success": False, "error": f"Unknown model type: {model_type}"})
        
        # Train model
        model.fit(X, y)
        
        # Save model
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            pickle.dump(model, f)
        
        return json.dumps({
            "success": True,
            "model_type": model_type,
            "problem_type": problem_type,
            "n_features": len(feature_cols),
            "n_samples": len(X),
            "output_path": output_path
        }, indent=2)
        
    except Exception as e:
        return json.dumps({"success": False, "error": f"Training failed: {str(e)}"})


@tool
def cross_validate_model_tool(
    data_path: str,
    target_column: str,
    model_type: str,
    model_params: str,
    n_folds: int = 5,
    id_column: Optional[str] = None
) -> str:
    """
    Cross-validate a model and return CV scores.
    
    Args:
        data_path: Path to training data
        target_column: Name of target column
        model_type: Type of model
        model_params: JSON string with model parameters
        n_folds: Number of CV folds
        id_column: Name of ID column to exclude
        
    Returns:
        JSON string with CV scores and statistics
    """
    try:
        from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
        from sklearn.metrics import roc_auc_score, mean_squared_error
        import lightgbm as lgb
        import xgboost as xgb
        
        # Load data
        df = pd.read_parquet(data_path) if Path(data_path).suffix == '.parquet' else pd.read_csv(data_path)
        
        # Prepare features and target
        if id_column is None:
            id_column = df.columns[0]
        
        feature_cols = [col for col in df.columns if col not in [id_column, target_column]]
        X = df[feature_cols]
        y = df[target_column]
        
        # Parse parameters
        params = json.loads(model_params) if model_params else {}
        
        # Determine problem type and metric
        if y.nunique() == 2:
            problem_type = 'binary_classification'
            scoring = 'roc_auc'
            cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        elif y.nunique() < 20:
            problem_type = 'multiclass_classification'
            scoring = 'accuracy'
            cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        else:
            problem_type = 'regression'
            scoring = 'neg_root_mean_squared_error'
            cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        # Initialize model
        if model_type == 'lightgbm':
            model = lgb.LGBMClassifier(**params) if 'classification' in problem_type else lgb.LGBMRegressor(**params)
        elif model_type == 'xgboost':
            model = xgb.XGBClassifier(**params) if 'classification' in problem_type else xgb.XGBRegressor(**params)
        else:
            return json.dumps({"success": False, "error": f"Model type {model_type} not supported for CV"})
        
        # Cross-validate
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        
        return json.dumps({
            "success": True,
            "model_type": model_type,
            "problem_type": problem_type,
            "metric": scoring,
            "cv_scores": scores.tolist(),
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "n_folds": n_folds
        }, indent=2)
        
    except Exception as e:
        return json.dumps({"success": False, "error": f"Cross-validation failed: {str(e)}"})


@tool
def get_feature_importance_tool(model_path: str, feature_names_json: str) -> str:
    """
    Get feature importance from a trained model.
    
    Args:
        model_path: Path to saved model file
        feature_names_json: JSON string with list of feature names
        
    Returns:
        JSON string with feature importance rankings
    """
    try:
        # Load model
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        # Get feature names
        feature_names = json.loads(feature_names_json)
        
        # Get feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_)
        else:
            return json.dumps({"error": "Model does not support feature importance"})
        
        # Create importance ranking
        importance_dict = dict(zip(feature_names, importances.tolist()))
        sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        
        return json.dumps({
            "feature_importance": dict(sorted_importance[:20]),  # Top 20
            "total_features": len(feature_names)
        }, indent=2)
        
    except Exception as e:
        return json.dumps({"error": f"Failed to get feature importance: {str(e)}"})


@tool
def generate_predictions_tool(
    model_path: str,
    test_data_path: str,
    output_path: str,
    id_column: Optional[str] = None,
    target_column: Optional[str] = None
) -> str:
    """
    Generate predictions using a trained model.
    
    Args:
        model_path: Path to saved model file
        test_data_path: Path to test data
        output_path: Path to save predictions
        id_column: Name of ID column
        target_column: Name of target column (for output)
        
    Returns:
        JSON string with prediction results
    """
    try:
        # Load model
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        # Load test data
        df = pd.read_parquet(test_data_path) if Path(test_data_path).suffix == '.parquet' else pd.read_csv(test_data_path)
        
        # Identify ID column
        if id_column is None:
            id_column = df.columns[0]
        
        # Get feature columns (exclude ID)
        feature_cols = [col for col in df.columns if col != id_column]
        X_test = df[feature_cols]
        
        # Generate predictions
        if hasattr(model, 'predict_proba'):
            # Binary classification - use probability of positive class
            predictions = model.predict_proba(X_test)[:, 1]
        else:
            predictions = model.predict(X_test)
        
        # Create submission dataframe
        if target_column is None:
            target_column = 'target'
        
        submission = pd.DataFrame({
            id_column: df[id_column],
            target_column: predictions
        })
        
        # Save predictions
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(output_path, index=False)
        
        return json.dumps({
            "success": True,
            "n_predictions": len(predictions),
            "output_path": output_path,
            "prediction_range": {
                "min": float(predictions.min()),
                "max": float(predictions.max()),
                "mean": float(predictions.mean())
            }
        }, indent=2)
        
    except Exception as e:
        return json.dumps({"success": False, "error": f"Prediction generation failed: {str(e)}"})
