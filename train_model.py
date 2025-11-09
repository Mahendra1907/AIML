"""
ML Model Training Script for Cricket Score Prediction
Trains separate models for T20, ODI, and Test formats
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import sys

# Note: XGBoost and LightGBM require additional system dependencies
# For now, we'll use Random Forest which works out of the box
# To enable XGBoost, install: brew install libomp (on macOS)
# Then reinstall xgboost: pip install xgboost

HAS_XGBOOST = False
HAS_LIGHTGBM = False
xgb = None
lgb = None

# Uncomment the following to enable XGBoost/LightGBM if dependencies are installed:
# try:
#     import xgboost as xgb
#     HAS_XGBOOST = True
# except:
#     pass
# 
# try:
#     import lightgbm as lgb
#     HAS_LIGHTGBM = True
# except:
#     pass
    
import joblib
import os

def load_and_prepare_data(csv_file='cricket_data.csv'):
    """Load and prepare data for training"""
    df = pd.read_csv(csv_file)
    
    # Select features
    categorical_features = ['batting_team', 'bowling_team', 'venue', 
                           'weather_conditions', 'pitch_type', 'ground_size']
    numerical_features = ['current_score', 'overs_completed', 'wickets_fallen',
                         'runs_in_last_5_overs', 'wickets_in_last_5_overs',
                         'strike_rate', 'bowler_economy']
    
    # Create label encoders for each categorical feature
    label_encoders = {}
    df_encoded = df.copy()
    
    for col in categorical_features:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df[col])
        label_encoders[col] = le
    
    # Prepare features and target
    features = categorical_features + numerical_features
    X = df_encoded[features]
    y = df_encoded['final_score']
    
    # Also return format for filtering and label encoders
    return X, y, df['match_format'], label_encoders, categorical_features, numerical_features, df

def train_model_for_format(X, y, formats, format_type, model_type='xgboost'):
    """Train a model for a specific format"""
    # Filter data for this format
    format_mask = formats == format_type
    X_format = X[format_mask]
    y_format = y[format_mask]
    
    if len(X_format) == 0:
        print(f"No data found for {format_type}")
        return None, None, None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_format, y_format, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining {model_type} model for {format_type}...")
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Train model
    if model_type == 'xgboost' and HAS_XGBOOST and xgb is not None:
        try:
            model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            )
        except Exception:
            # Fallback to Random Forest if XGBoost fails
            model_type = 'random_forest'
            model = RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                random_state=42,
                n_jobs=-1
            )
    elif model_type == 'lightgbm' and HAS_LIGHTGBM and lgb is not None:
        model = lgb.LGBMRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
    else:  # random_forest (default)
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"R² Score: {r2:.4f}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    
    return model, {'r2': r2, 'mae': mae, 'rmse': rmse}, (X_test, y_test, y_pred)

def train_all_models():
    """Train models for all formats"""
    print("Loading data...")
    X, y, formats, label_encoders, cat_features, num_features, df_original = load_and_prepare_data()
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Train models for each format
    formats_list = ['T20', 'ODI', 'Test']
    model_types = ['random_forest']  # Default to Random Forest
    if HAS_XGBOOST:
        model_types.insert(0, 'xgboost')  # Prefer XGBoost if available
    if HAS_LIGHTGBM:
        model_types.append('lightgbm')
    
    results = {}
    
    for format_type in formats_list:
        format_results = {}
        
        for model_type in model_types:
            model, metrics, test_data = train_model_for_format(
                X, y, formats, format_type, model_type
            )
            
            if model is not None:
                # Save model
                model_filename = f'models/{format_type.lower()}_{model_type}_model.pkl'
                joblib.dump(model, model_filename)
                print(f"Saved model to {model_filename}")
                
                format_results[model_type] = {
                    'model': model,
                    'metrics': metrics,
                    'test_data': test_data
                }
        
        results[format_type] = format_results
    
    # Save encoding information
    encoding_info = {
        'label_encoders': label_encoders,
        'cat_features': cat_features,
        'num_features': num_features,
        'teams': sorted(df_original['batting_team'].unique().tolist()),
        'venues': sorted(df_original['venue'].unique().tolist()),
        'weather_conditions': sorted(df_original['weather_conditions'].unique().tolist()),
        'pitch_types': sorted(df_original['pitch_type'].unique().tolist()),
        'ground_sizes': sorted(df_original['ground_size'].unique().tolist()),
    }
    
    # Save feature encoding mappings
    joblib.dump(encoding_info, 'models/encoding_info.pkl')
    
    # Print best models
    print("\n" + "="*50)
    print("MODEL COMPARISON SUMMARY")
    print("="*50)
    
    for format_type in formats_list:
        print(f"\n{format_type}:")
        for model_type in model_types:
            if model_type in results[format_type]:
                metrics = results[format_type][model_type]['metrics']
                print(f"  {model_type:15s} - R²: {metrics['r2']:.4f}, MAE: {metrics['mae']:.2f}, RMSE: {metrics['rmse']:.2f}")
    
    return results

if __name__ == "__main__":
    # Check if data exists
    if not os.path.exists('cricket_data.csv'):
        print("cricket_data.csv not found. Please run data_generator.py first.")
    else:
        results = train_all_models()
        print("\nTraining completed!")

