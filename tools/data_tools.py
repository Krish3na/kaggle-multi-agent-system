"""
Data Processing Tools

LangChain tools for data analysis and preprocessing.
"""

import json
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np
from langchain_core.tools import tool


@tool
def analyze_dataset_tool(data_path: str, max_rows: int = 1000) -> str:
    """
    Analyze a dataset and return comprehensive statistics.
    
    Args:
        data_path: Absolute path to the CSV or parquet file
        max_rows: Maximum rows to analyze (for performance)
        
    Returns:
        JSON string with dataset analysis including shape, dtypes, missing values, and statistics
    """
    try:
        file_path = Path(data_path)
        
        # Load data
        if file_path.suffix == '.csv':
            df = pd.read_csv(file_path, nrows=max_rows)
        elif file_path.suffix == '.parquet':
            df = pd.read_parquet(file_path)
            if len(df) > max_rows:
                df = df.head(max_rows)
        else:
            return json.dumps({"error": f"Unsupported file format: {file_path.suffix}"})
        
        # Basic info
        analysis = {
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
        }
        
        # Numerical columns statistics
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numerical_cols:
            analysis["numerical_stats"] = df[numerical_cols].describe().to_dict()
        
        # Categorical columns info
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        if categorical_cols:
            analysis["categorical_info"] = {
                col: {
                    "unique_values": int(df[col].nunique()),
                    "top_values": df[col].value_counts().head(5).to_dict()
                }
                for col in categorical_cols
            }
        
        # Memory usage
        analysis["memory_usage_mb"] = float(df.memory_usage(deep=True).sum() / 1024 / 1024)
        
        return json.dumps(analysis, indent=2)
        
    except Exception as e:
        return json.dumps({"error": f"Failed to analyze dataset: {str(e)}"})


@tool
def preprocess_data_tool(
    input_path: str,
    output_path: str,
    target_column: Optional[str] = None,
    id_column: Optional[str] = None
) -> str:
    """
    Preprocess dataset with standard cleaning operations.
    
    Args:
        input_path: Path to input CSV/parquet file
        output_path: Path to save processed data
        target_column: Name of target column (optional)
        id_column: Name of ID column (optional)
        
    Returns:
        JSON string with preprocessing results
    """
    try:
        # Load data
        input_file = Path(input_path)
        if input_file.suffix == '.csv':
            df = pd.read_csv(input_path)
        else:
            df = pd.read_parquet(input_path)
        
        original_shape = df.shape
        
        # Identify columns
        if id_column is None:
            id_column = df.columns[0]  # Assume first column is ID
        
        feature_cols = [col for col in df.columns if col not in [id_column, target_column]]
        
        # Handle missing values
        for col in feature_cols:
            if df[col].dtype in ['float64', 'int64']:
                # Numerical: fill with median
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
            else:
                # Categorical: fill with mode or 'missing'
                mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else 'missing'
                df[col].fillna(mode_val, inplace=True)
        
        # Encode categorical variables
        categorical_cols = df[feature_cols].select_dtypes(include=['object']).columns.tolist()
        for col in categorical_cols:
            df[col] = pd.Categorical(df[col]).codes
        
        # Save processed data
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        if output_file.suffix == '.parquet':
            df.to_parquet(output_path, index=False)
        else:
            df.to_csv(output_path, index=False)
        
        return json.dumps({
            "success": True,
            "original_shape": original_shape,
            "processed_shape": df.shape,
            "categorical_encoded": categorical_cols,
            "output_path": output_path
        }, indent=2)
        
    except Exception as e:
        return json.dumps({"success": False, "error": f"Preprocessing failed: {str(e)}"})


@tool
def engineer_features_tool(
    data_path: str,
    output_path: str,
    feature_instructions: str
) -> str:
    """
    Apply feature engineering based on instructions.
    
    Args:
        data_path: Path to input data
        output_path: Path to save engineered data
        feature_instructions: JSON string with feature engineering instructions
        
    Returns:
        JSON string with feature engineering results
    """
    try:
        # Load data
        df = pd.read_parquet(data_path) if Path(data_path).suffix == '.parquet' else pd.read_csv(data_path)
        
        original_features = len(df.columns)
        
        # Parse instructions
        instructions = json.loads(feature_instructions)
        
        # Apply feature engineering based on instructions
        # This is a simplified version - in practice, you'd have more sophisticated logic
        
        if "interactions" in instructions:
            for interaction in instructions["interactions"]:
                col1, col2 = interaction["columns"]
                if col1 in df.columns and col2 in df.columns:
                    df[f"{col1}_{col2}_interaction"] = df[col1] * df[col2]
        
        if "polynomials" in instructions:
            for poly in instructions["polynomials"]:
                col = poly["column"]
                degree = poly["degree"]
                if col in df.columns:
                    df[f"{col}_pow{degree}"] = df[col] ** degree
        
        # Save engineered data
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        
        return json.dumps({
            "success": True,
            "original_features": original_features,
            "new_features": len(df.columns),
            "added_features": len(df.columns) - original_features,
            "output_path": output_path
        }, indent=2)
        
    except Exception as e:
        return json.dumps({"success": False, "error": f"Feature engineering failed: {str(e)}"})


@tool
def create_cv_splits_tool(
    data_path: str,
    target_column: str,
    n_splits: int = 5,
    strategy: str = "stratified"
) -> str:
    """
    Create cross-validation splits.
    
    Args:
        data_path: Path to data file
        target_column: Name of target column
        n_splits: Number of CV folds
        strategy: CV strategy ('stratified', 'kfold', 'grouped')
        
    Returns:
        JSON string with CV split information
    """
    try:
        from sklearn.model_selection import StratifiedKFold, KFold
        
        # Load data
        df = pd.read_parquet(data_path) if Path(data_path).suffix == '.parquet' else pd.read_csv(data_path)
        
        y = df[target_column]
        
        if strategy == "stratified":
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            splits = list(cv.split(df, y))
        else:
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
            splits = list(cv.split(df))
        
        # Calculate split sizes
        split_info = []
        for i, (train_idx, val_idx) in enumerate(splits):
            split_info.append({
                "fold": i + 1,
                "train_size": len(train_idx),
                "val_size": len(val_idx)
            })
        
        return json.dumps({
            "success": True,
            "strategy": strategy,
            "n_splits": n_splits,
            "total_samples": len(df),
            "splits": split_info
        }, indent=2)
        
    except Exception as e:
        return json.dumps({"success": False, "error": f"CV split creation failed: {str(e)}"})
