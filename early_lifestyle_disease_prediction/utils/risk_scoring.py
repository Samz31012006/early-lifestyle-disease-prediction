import numpy as np
import pandas as pd
import joblib
import os
from typing import Dict, Tuple, Union

class RiskScoringSystem:
    def __init__(self, models_dir: str = "../models"):
        """
        Initialize the risk scoring system with trained models
        
        Args:
            models_dir: Directory containing the trained models and preprocessor
        """
        self.models_dir = models_dir
        self.preprocessor = None
        self.diabetes_models = {}
        self.hypertension_models = {}
        self.load_models()
        
    def load_models(self):
        """Load all trained models and preprocessor"""
        # Load preprocessor
        preprocessor_path = os.path.join(self.models_dir, "preprocessor.pkl")
        if os.path.exists(preprocessor_path):
            self.preprocessor = joblib.load(preprocessor_path)
        else:
            raise FileNotFoundError(f"Preprocessor not found at {preprocessor_path}")
        
        # Load diabetes models
        diabetes_model_files = [
            f for f in os.listdir(self.models_dir) 
            if f.startswith("diabetes_") and f.endswith(".pkl")
        ]
        for model_file in diabetes_model_files:
            model_name = model_file.replace("diabetes_", "").replace(".pkl", "")
            model_path = os.path.join(self.models_dir, model_file)
            self.diabetes_models[model_name] = joblib.load(model_path)
        
        # Load hypertension models
        hypertension_model_files = [
            f for f in os.listdir(self.models_dir) 
            if f.startswith("hypertension_") and f.endswith(".pkl")
        ]
        for model_file in hypertension_model_files:
            model_name = model_file.replace("hypertension_", "").replace(".pkl", "")
            model_path = os.path.join(self.models_dir, model_file)
            self.hypertension_models[model_name] = joblib.load(model_path)
    
    def predict_risk(self, lifestyle_data: Union[Dict, pd.DataFrame], 
                     model_type: str = "random_forest") -> Dict[str, float]:
        """
        Predict diabetes and hypertension risk scores
        
        Args:
            lifestyle_data: Dictionary or DataFrame with lifestyle features
            model_type: Type of model to use ('random_forest', 'gradient_boosting', 'logistic_regression')
            
        Returns:
            Dictionary with diabetes_risk and hypertension_risk scores (0-1)
        """
        # Convert dict to DataFrame if needed
        if isinstance(lifestyle_data, dict):
            lifestyle_data = pd.DataFrame([lifestyle_data])
        
        # Preprocess the data
        if self.preprocessor is None:
            raise ValueError("Preprocessor not loaded")
            
        # Transform the data
        processed_data = self.preprocessor.transform(lifestyle_data)
        
        # Get predictions from models
        diabetes_model = self.diabetes_models.get(model_type)
        hypertension_model = self.hypertension_models.get(model_type)
        
        if diabetes_model is None:
            raise ValueError(f"Diabetes model {model_type} not found")
        if hypertension_model is None:
            raise ValueError(f"Hypertension model {model_type} not found")
        
        # Get probability predictions (probability of positive class)
        diabetes_prob = diabetes_model.predict_proba(processed_data)[:, 1]
        hypertension_prob = hypertension_model.predict_proba(processed_data)[:, 1]
        
        # Return as dictionary
        result = {
            "diabetes_risk": float(diabetes_prob[0]),
            "hypertension_risk": float(hypertension_prob[0])
        }
        
        return result
    
    def get_risk_category(self, risk_score: float) -> str:
        """
        Convert risk score to risk category
        
        Args:
            risk_score: Risk score between 0 and 1
            
        Returns:
            Risk category string
        """
        if risk_score < 0.3:
            return "Low"
        elif risk_score < 0.7:
            return "Moderate"
        else:
            return "High"
    
    def predict_with_categories(self, lifestyle_data: Union[Dict, pd.DataFrame], 
                               model_type: str = "random_forest") -> Dict[str, Union[float, str]]:
        """
        Predict risk scores and return with categories
        
        Args:
            lifestyle_data: Dictionary or DataFrame with lifestyle features
            model_type: Type of model to use
            
        Returns:
            Dictionary with risk scores and categories
        """
        risks = self.predict_risk(lifestyle_data, model_type)
        
        result = {
            "diabetes_risk": risks["diabetes_risk"],
            "diabetes_risk_category": self.get_risk_category(risks["diabetes_risk"]),
            "hypertension_risk": risks["hypertension_risk"],
            "hypertension_risk_category": self.get_risk_category(risks["hypertension_risk"])
        }
        
        return result

def create_sample_input() -> Dict:
    """Create a sample input for testing"""
    return {
        "age": 45,
        "bmi": 28.5,
        "physically_active": 1,  # 1 for yes, 0 for no
        "fruit_vegetable_consumption": 3,  # 1-5 scale
        "smoking": 0,  # 1 for yes, 0 for no
        "alcohol_consumption": 2,  # 1-5 scale
        "sleep_hours": 7,
        "stress_level": 3,  # 1-5 scale
        "family_history_diabetes": 1,  # 1 for yes, 0 for no
        "family_history_hypertension": 0  # 1 for yes, 0 for no
    }

if __name__ == "__main__":
    # Test the risk scoring system
    scorer = RiskScoringSystem()
    
    # Test with sample input
    sample_input = create_sample_input()
    print("Sample Input:")
    for k, v in sample_input.items():
        print(f"  {k}: {v}")
    
    print("\nRisk Predictions:")
    risks = scorer.predict_with_categories(sample_input)
    print(f"  Diabetes Risk: {risks['diabetes_risk']:.3f} ({risks['diabetes_risk_category']})")
    print(f"  Hypertension Risk: {risks['hypertension_risk']:.3f} ({risks['hypertension_risk_category']})")
    
    # Test with different model types
    print("\nTesting different model types:")
    for model_type in ["random_forest", "gradient_boosting", "logistic_regression"]:
        try:
            risks = scorer.predict_risk(sample_input, model_type)
            print(f"  {model_type}: Diabetes={risks['diabetes_risk']:.3f}, Hypertension={risks['hypertension_risk']:.3f}")
        except Exception as e:
            print(f"  {model_type}: Error - {e}")