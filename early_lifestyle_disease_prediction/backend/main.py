from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Union
import sys
import os

# Add the utils directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from risk_scoring import RiskScoringSystem
from recommendations import HealthRecommendationEngine

app = FastAPI(
    title="Early Lifestyle Disease Risk Prediction API",
    description="API for predicting diabetes and hypertension risk based on lifestyle data",
    version="1.0.0"
)

# Initialize the risk scoring and recommendation engines
risk_scorer = RiskScoringSystem()
recommendation_engine = HealthRecommendationEngine()

# Pydantic models for request/response
class LifestyleData(BaseModel):
    age: float
    bmi: float
    physically_active: int  # 1 for yes, 0 for no
    fruit_vegetable_consumption: int  # 1-5 scale
    smoking: int  # 1 for yes, 0 for no
    alcohol_consumption: int  # 1-5 scale
    sleep_hours: float
    stress_level: int  # 1-5 scale
    family_history_diabetes: int  # 1 for yes, 0 for no
    family_history_hypertension: int  # 1 for yes, 0 for no

class RiskPredictionResponse(BaseModel):
    diabetes_risk: float
    diabetes_risk_category: str
    hypertension_risk: float
    hypertension_risk_category: str
    model_used: str

class RecommendationsResponse(BaseModel):
    diabetes: Dict[str, Union[float, str, List[str]]]
    hypertension: Dict[str, Union[float, str, List[str]]]

class CombinedResponse(BaseModel):
    risk_prediction: RiskPredictionResponse
    recommendations: RecommendationsResponse

@app.get("/")
async def root():
    return {
        "message": "Early Lifestyle Disease Risk Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Get risk predictions",
            "/recommendations": "POST - Get personalized recommendations",
            "/combined": "POST - Get both risk predictions and recommendations"
        }
    }

@app.post("/predict", response_model=RiskPredictionResponse)
async def predict_risk(lifestyle_data: LifestyleData, model_type: str = "random_forest"):
    """
    Predict diabetes and hypertension risk based on lifestyle data
    """
    try:
        # Convert Pydantic model to dict
        data_dict = lifestyle_data.dict()
        
        # Get risk predictions
        risks = risk_scorer.predict_with_categories(data_dict, model_type)
        
        return RiskPredictionResponse(
            diabetes_risk=risks["diabetes_risk"],
            diabetes_risk_category=risks["diabetes_risk_category"],
            hypertension_risk=risks["hypertension_risk"],
            hypertension_risk_category=risks["hypertension_risk_category"],
            model_used=model_type
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error predicting risk: {str(e)}")

@app.post("/recommendations", response_model=RecommendationsResponse)
async def get_recommendations(lifestyle_data: LifestyleData, 
                            diabetes_risk: float = None, 
                            hypertension_risk: float = None):
    """
    Get personalized preventive health recommendations
    """
    try:
        # Convert Pydantic model to dict
        data_dict = lifestyle_data.dict()
        
        # If risk scores not provided, predict them first
        if diabetes_risk is None or hypertension_risk is None:
            risks = risk_scorer.predict_with_categories(data_dict)
            diabetes_risk = risks["diabetes_risk"]
            hypertension_risk = risks["hypertension_risk"]
        
        # Get recommendations
        recommendations = recommendation_engine.get_personalized_recommendations(
            data_dict, diabetes_risk, hypertension_risk
        )
        
        return RecommendationsResponse(
            diabetes=recommendations["diabetes"],
            hypertension=recommendations["hypertension"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating recommendations: {str(e)}")

@app.post("/combined", response_model=CombinedResponse)
async def get_combined_assessment(lifestyle_data: LifestyleData, model_type: str = "random_forest"):
    """
    Get both risk predictions and personalized recommendations in one call
    """
    try:
        # Convert Pydantic model to dict
        data_dict = lifestyle_data.dict()
        
        # Get risk predictions
        risks = risk_scorer.predict_with_categories(data_dict, model_type)
        
        # Get recommendations
        recommendations = recommendation_engine.get_personalized_recommendations(
            data_dict, risks["diabetes_risk"], risks["hypertension_risk"]
        )
        
        return CombinedResponse(
            risk_prediction=RiskPredictionResponse(
                diabetes_risk=risks["diabetes_risk"],
                diabetes_risk_category=risks["diabetes_risk_category"],
                hypertension_risk=risks["hypertension_risk"],
                hypertension_risk_category=risks["hypertension_risk_category"],
                model_used=model_type
            ),
            recommendations=RecommendationsResponse(
                diabetes=recommendations["diabetes"],
                hypertension=recommendations["hypertension"]
            )
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in combined assessment: {str(e)}")

@app.get("/model-types")
async def get_available_model_types():
    """
    Get list of available model types
    """
    return {
        "diabetes_models": list(risk_scorer.diabetes_models.keys()),
        "hypertension_models": list(risk_scorer.hypertension_models.keys())
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)