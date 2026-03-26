import pandas as pd
import numpy as np
import sys
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from sklearn.model_selection import GridSearchCV
import joblib

# Add the utils directory to the path
utils_path = os.path.join(os.path.dirname(__file__), '..', 'utils')
if utils_path not in sys.path:
    sys.path.append(utils_path)
from preprocessing import load_and_preprocess_data, create_train_test_split

def train_diabetes_model(X_train, y_train_diabetes, model_type='random_forest'):
    """Train a model for diabetes risk prediction"""
    if model_type == 'random_forest':
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10]
        }
    elif model_type == 'gradient_boosting':
        model = GradientBoostingClassifier(random_state=42)
        param_grid = {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        }
    elif model_type == 'logistic_regression':
        model = LogisticRegression(random_state=42, max_iter=1000)
        param_grid = {
            'C': [0.1, 1.0, 10.0],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
    elif model_type == 'svm':
        model = SVC(probability=True, random_state=42)
        param_grid = {
            'C': [0.1, 1.0, 10.0],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Perform grid search for hyperparameter tuning
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train, y_train_diabetes)
    
    return grid_search.best_estimator_

def train_hypertension_model(X_train, y_train_hypertension, model_type='random_forest'):
    """Train a model for hypertension risk prediction"""
    if model_type == 'random_forest':
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10]
        }
    elif model_type == 'gradient_boosting':
        model = GradientBoostingClassifier(random_state=42)
        param_grid = {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        }
    elif model_type == 'logistic_regression':
        model = LogisticRegression(random_state=42, max_iter=1000)
        param_grid = {
            'C': [0.1, 1.0, 10.0],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
    elif model_type == 'svm':
        model = SVC(probability=True, random_state=42)
        param_grid = {
            'C': [0.1, 1.0, 10.0],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Perform grid search for hyperparameter tuning
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train, y_train_hypertension)
    
    return grid_search.best_estimator_

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model performance"""
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"{model_name} Performance:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  AUC: {auc:.4f}")
    print(f"  Classification Report:\n{classification_report(y_test, y_pred)}")
    
    return accuracy, auc

def main():
    # Load and preprocess data
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_lifestyle_data.csv')
    print("Loading and preprocessing data from:", data_path)
    X, y, preprocessor = load_and_preprocess_data(data_path)
    
    # Split features and targets
    y_diabetes = y['diabetes_risk'] if isinstance(y, pd.DataFrame) else y[:, 0]
    y_hypertension = y['hypertension_risk'] if isinstance(y, pd.DataFrame) else y[:, 1]
    
    # Convert continuous risk scores to binary classification for simplicity
    # In a real scenario, we might use regression or keep as probabilities
    y_diabetes_binary = (y_diabetes > 0.5).astype(int)
    y_hypertension_binary = (y_hypertension > 0.5).astype(int)
    
    # Create train-test split
    print("Creating train-test splits...")
    X_train, X_test, y_diabetes_train, y_diabetes_test = create_train_test_split(
        X, y_diabetes_binary, test_size=0.2, random_state=42)
    _, _, y_hypertension_train, y_hypertension_test = create_train_test_split(
        X, y_hypertension_binary, test_size=0.2, random_state=42)
    
    # Train diabetes models
    print("\nTraining diabetes risk models...")
    diabetes_models = {}
    for model_type in ['random_forest', 'gradient_boosting', 'logistic_regression']:
        print(f"Training {model_type} for diabetes prediction...")
        model = train_diabetes_model(X_train, y_diabetes_train, model_type)
        diabetes_models[model_type] = model
        
        # Evaluate
        evaluate_model(model, X_test, y_diabetes_test, f"Diabetes {model_type.replace('_', ' ').title()}")
        
        # Save model
        model_dir = "../models"
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model, os.path.join(model_dir, f"diabetes_{model_type}.pkl"))
    
    # Train hypertension models
    print("\nTraining hypertension risk models...")
    hypertension_models = {}
    for model_type in ['random_forest', 'gradient_boosting', 'logistic_regression']:
        print(f"Training {model_type} for hypertension prediction...")
        model = train_hypertension_model(X_train, y_hypertension_train, model_type)
        hypertension_models[model_type] = model
        
        # Evaluate
        evaluate_model(model, X_test, y_hypertension_test, f"Hypertension {model_type.replace('_', ' ').title()}")
        
        # Save model
        model_dir = "../models"
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model, os.path.join(model_dir, f"hypertension_{model_type}.pkl"))
    
    # Save preprocessor
    joblib.dump(preprocessor, os.path.join("../models", "preprocessor.pkl"))
    print("\nModels and preprocessor saved successfully!")

if __name__ == "__main__":
    main()