class HealthRecommendationEngine:
    """Engine for generating personalized preventive health recommendations"""
    
    def __init__(self):
        # Initialize recommendation rules
        self.recommendations = {
            'diabetes': {
                'age': {
                    'threshold': 45,
                    'advice': "Consider regular diabetes screening starting at age 45, or earlier if you have other risk factors."
                },
                'bmi': {
                    'threshold': 25,
                    'advice': "Maintain a healthy weight (BMI 18.5-24.9) through balanced diet and regular exercise to reduce diabetes risk."
                },
                'physically_active': {
                    'threshold': 0,  # 0 means not active
                    'advice': "Engage in at least 150 minutes of moderate-intensity aerobic activity per week, or 75 minutes of vigorous-intensity activity."
                },
                'fruit_vegetable_consumption': {
                    'threshold': 3,  # 1-5 scale, below 3 is low
                    'advice': "Increase daily fruit and vegetable intake to at least 5 servings per day for better nutrition and diabetes prevention."
                },
                'smoking': {
                    'threshold': 0,  # 0 means non-smoker, so advice for smokers
                    'advice': "Quit smoking to significantly reduce your risk of diabetes and improve overall health. Seek support from cessation programs if needed."
                },
                'alcohol_consumption': {
                    'threshold': 2,  # 1-5 scale, above 2 is concerning
                    'advice': "Limit alcohol consumption to moderate levels (up to 1 drink per day for women, 2 for men) to reduce diabetes risk."
                },
                'sleep_hours': {
                    'threshold': 6,  # Below 6 hours is concerning
                    'advice': "Aim for 7-9 hours of quality sleep per night, as poor sleep can affect insulin resistance and diabetes risk."
                },
                'stress_level': {
                    'threshold': 3,  # 1-5 scale, above 3 is high
                    'advice': "Practice stress management techniques such as meditation, deep breathing, or yoga to help control blood sugar levels."
                },
                'family_history_diabetes': {
                    'threshold': 0,  # 0 means no family history, so advice for those with history
                    'advice': "Given your family history of diabetes, maintain regular check-ups and monitor your blood sugar levels periodically."
                }
            },
            'hypertension': {
                'age': {
                    'threshold': 40,
                    'advice': "Monitor your blood pressure regularly, especially after age 40, as hypertension risk increases with age."
                },
                'bmi': {
                    'threshold': 25,
                    'advice': "Maintain a healthy weight to reduce strain on your cardiovascular system and lower blood pressure."
                },
                'physically_active': {
                    'threshold': 0,
                    'advice': "Regular physical activity helps lower blood pressure. Aim for at least 30 minutes of moderate exercise most days of the week."
                },
                'fruit_vegetable_consumption': {
                    'threshold': 3,
                    'advice': "Follow a DASH (Dietary Approaches to Stop Hypertension) diet rich in fruits, vegetables, whole grains, and low-fat dairy."
                },
                'smoking': {
                    'threshold': 0,
                    'advice': "Smoking damages blood vessels and can raise blood pressure. Quitting is one of the best things you can do for your heart health."
                },
                'alcohol_consumption': {
                    'threshold': 2,
                    'advice': "Limit alcohol intake as excessive consumption can raise blood pressure. Stick to moderate drinking guidelines."
                },
                'sleep_hours': {
                    'threshold': 6,
                    'advice': "Poor sleep quality and duration can contribute to hypertension. Prioritize good sleep hygiene for better blood pressure control."
                },
                'stress_level': {
                    'threshold': 3,
                    'advice': "Chronic stress can contribute to high blood pressure. Incorporate relaxation techniques into your daily routine."
                },
                'family_history_hypertension': {
                    'threshold': 0,
                    'advice': "With a family history of hypertension, be proactive about monitoring your blood pressure and maintaining a heart-healthy lifestyle."
                }
            }
        }
        
        # General recommendations that apply regardless of risk level
        self.general_recommendations = {
            'diabetes': [
                "Stay hydrated by drinking plenty of water throughout the day.",
                "Choose whole grains over refined carbohydrates for better blood sugar control.",
                "Include lean proteins and healthy fats in your meals to promote satiety.",
                "Monitor portion sizes to avoid overeating and maintain healthy weight."
            ],
            'hypertension': [
                "Reduce sodium intake to less than 2,300 mg per day (ideally 1,500 mg if you have hypertension).",
                "Increase potassium-rich foods like bananas, spinach, and sweet potatoes.",
                "Limit processed and packaged foods which often contain high levels of sodium.",
                "Consider incorporating garlic, hibiscus tea, or omega-3 rich foods known to support healthy blood pressure."
            ]
        }
    
    def get_personalized_recommendations(self, lifestyle_data: dict, 
                                       diabetes_risk: float, 
                                       hypertension_risk: float) -> dict:
        """
        Generate personalized recommendations based on lifestyle data and risk scores
        
        Args:
            lifestyle_data: Dictionary with lifestyle factors
            diabetes_risk: Diabetes risk score (0-1)
            hypertension_risk: Hypertension risk score (0-1)
            
        Returns:
            Dictionary with recommendations for diabetes and hypertension prevention
        """
        diabetes_advice = []
        hypertension_advice = []
        
        # Get risk categories
        diabetes_category = self._get_risk_category(diabetes_risk)
        hypertension_category = self._get_risk_category(hypertension_risk)
        
        # Generate diabetes recommendations
        for factor, rules in self.recommendations['diabetes'].items():
            if factor in lifestyle_data:
                value = lifestyle_data[factor]
                # Check if the factor indicates increased risk
                if self._is_risk_factor_present(factor, value, rules['threshold']):
                    diabetes_advice.append(rules['advice'])
        
        # Generate hypertension recommendations
        for factor, rules in self.recommendations['hypertension'].items():
            if factor in lifestyle_data:
                value = lifestyle_data[factor]
                # Check if the factor indicates increased risk
                if self._is_risk_factor_present(factor, value, rules['threshold']):
                    hypertension_advice.append(rules['advice'])
        
        # Add general recommendations based on risk level
        if diabetes_risk > 0.3:  # Moderate or high risk
            diabetes_advice.extend(self.general_recommendations['diabetes'][:2])  # Add first 2 general tips
        if hypertension_risk > 0.3:  # Moderate or high risk
            hypertension_advice.extend(self.general_recommendations['hypertension'][:2])  # Add first 2 general tips
        
        # Remove duplicates while preserving order
        diabetes_advice = list(dict.fromkeys(diabetes_advice))
        hypertension_advice = list(dict.fromkeys(hypertension_advice))
        
        return {
            'diabetes': {
                'risk_score': diabetes_risk,
                'risk_category': diabetes_category,
                'recommendations': diabetes_advice if diabetes_advice else [
                    "Your diabetes risk appears to be low. Maintain your healthy lifestyle habits!"
                ]
            },
            'hypertension': {
                'risk_score': hypertension_risk,
                'risk_category': hypertension_category,
                'recommendations': hypertension_advice if hypertension_advice else [
                    "Your hypertension risk appears to be low. Continue with your heart-healthy lifestyle!"
                ]
            }
        }
    
    def _is_risk_factor_present(self, factor: str, value: any, threshold: any) -> bool:
        """
        Determine if a lifestyle factor indicates increased risk based on its value and threshold
        
        Args:
            factor: Name of the lifestyle factor
            value: Current value of the factor
            threshold: Threshold value for risk
            
        Returns:
            Boolean indicating if the factor presents a risk
        """
        # Handle different types of factors
        if factor in ['physically_active', 'smoking', 'family_history_diabetes', 'family_history_hypertension']:
            # Binary factors: 1 indicates risk factor present (except physically_active where 0 is risk)
            if factor == 'physically_active':
                return value == 0  # Not active is risk
            else:
                return value == 1  # Yes/present is risk
        elif factor in ['fruit_vegetable_consumption', 'sleep_hours']:
            # Lower values indicate risk
            return value < threshold
        else:
            # Higher values indicate risk (age, bmi, alcohol_consumption, stress_level)
            return value > threshold
    
    def _get_risk_category(self, risk_score: float) -> str:
        """Convert risk score to category"""
        if risk_score < 0.3:
            return "Low"
        elif risk_score < 0.7:
            return "Moderate"
        else:
            return "High"

def create_sample_lifestyle_data() -> dict:
    """Create sample lifestyle data for testing"""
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
    # Test the recommendation engine
    engine = HealthRecommendationEngine()
    
    # Test with sample data
    sample_data = create_sample_lifestyle_data()
    print("Sample Lifestyle Data:")
    for k, v in sample_data.items():
        print(f"  {k}: {v}")
    
    # Mock risk scores for testing
    diabetes_risk = 0.65
    hypertension_risk = 0.45
    
    print(f"\nGenerating recommendations for Diabetes Risk: {diabetes_risk} and Hypertension Risk: {hypertension_risk}")
    
    recommendations = engine.get_personalized_recommendations(sample_data, diabetes_risk, hypertension_risk)
    
    print("\n=== DIABETES RECOMMENDATIONS ===")
    print(f"Risk Score: {recommendations['diabetes']['risk_score']:.3f}")
    print(f"Risk Category: {recommendations['diabetes']['risk_category']}")
    print("Recommendations:")
    for i, rec in enumerate(recommendations['diabetes']['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    print("\n=== HYPERTENSION RECOMMENDATIONS ===")
    print(f"Risk Score: {recommendations['hypertension']['risk_score']:.3f}")
    print(f"Risk Category: {recommendations['hypertension']['risk_category']}")
    print("Recommendations:")
    for i, rec in enumerate(recommendations['hypertension']['recommendations'], 1):
        print(f"  {i}. {rec}")