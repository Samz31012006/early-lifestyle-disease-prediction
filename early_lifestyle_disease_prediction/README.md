# Early Lifestyle Disease Risk Prediction System

This project builds a predictive system to assess risks for diseases like diabetes and hypertension using lifestyle data. It provides risk scores and personalized preventive health recommendations.

## Project Structure

```
early_lifestyle_disease_prediction/
├── data/                    # Sample data files
├── datasets/               # Original datasets (if downloaded)
├── models/                 # Trained ML models and preprocessor
├── backend/                # FastAPI backend server
├── frontend/               # Streamlit frontend application
├── utils/                  # Utility modules
│   ├── preprocessing.py    # Data preprocessing pipeline
│   ├── risk_scoring.py     # Risk prediction system
│   └── recommendations.py  # Health recommendation engine
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Features

- **Risk Prediction**: Predicts diabetes and hypertension risk using trained ML models
- **Multiple Models**: Supports Random Forest, Gradient Boosting, and Logistic Regression
- **Personalized Recommendations**: Generates tailored health advice based on risk factors
- **REST API**: FastAPI backend for programmatic access
- **Web Interface**: Streamlit frontend for easy interaction
- **Risk Categorization**: Classifies risk as Low, Moderate, or High

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Train Models (if needed)
The models are already trained and saved in the `models/` directory. To retrain:
```bash
python models/train_models.py
```

### 2. Start the Backend Server
```bash
cd backend
python main.py
```
The API will be available at `http://localhost:8000`

### 3. Start the Frontend Application
```bash
cd frontend
streamlit run app.py
```
The web interface will be available at `http://localhost:8501`

### 4. Direct API Usage
You can also use the API directly:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 45,
    "bmi": 28.5,
    "physically_active": 1,
    "fruit_vegetable_consumption": 3,
    "smoking": 0,
    "alcohol_consumption": 2,
    "sleep_hours": 7,
    "stress_level": 3,
    "family_history_diabetes": 1,
    "family_history_hypertension": 0
  }'
```

## API Endpoints

- `GET /`: API information
- `POST /predict`: Get risk predictions
- `POST /recommendations`: Get personalized recommendations
- `POST /combined`: Get both risk predictions and recommendations
- `GET /model-types`: Get available model types

## Model Information

The system uses three types of machine learning models for each condition:
- Random Forest
- Gradient Boosting
- Logistic Regression

Models are trained on lifestyle features including:
- Age, BMI
- Physical activity level
- Fruit and vegetable consumption
- Smoking status
- Alcohol consumption
- Sleep hours
- Stress level
- Family history of diabetes/hypertension

## Disclaimer

This tool is for informational purposes only and does not constitute medical advice. 
Please consult with a healthcare professional for proper diagnosis and treatment.