import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

class LifestyleDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='mean')
        self.feature_columns = None
        self.target_columns = ['diabetes_risk', 'hypertension_risk']
        
    def fit(self, df):
        """Fit the preprocessor on the training data"""
        # Separate features and targets
        feature_df = df.drop(columns=self.target_columns, errors='ignore')
        target_df = df[self.target_columns] if all(col in df.columns for col in self.target_columns) else None
        
        # Identify column types
        numeric_columns = feature_df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = feature_df.select_dtypes(include=['object']).columns.tolist()
        
        # Store feature columns for later use
        self.feature_columns = numeric_columns + categorical_columns
        
        # Fit imputer on numeric data
        if numeric_columns:
            self.imputer.fit(feature_df[numeric_columns])
            
        # Fit label encoders on categorical data
        for col in categorical_columns:
            le = LabelEncoder()
            le.fit(feature_df[col].astype(str))
            self.label_encoders[col] = le
            
        # Fit scaler on processed numeric data
        if numeric_columns:
            # Transform numeric data
            numeric_data = self.imputer.transform(feature_df[numeric_columns])
            # Create a temporary dataframe for scaling
            temp_df = pd.DataFrame(numeric_data, columns=numeric_columns)
            # Add categorical data (encoded)
            for col in categorical_columns:
                temp_df[col] = self.label_encoders[col].transform(feature_df[col].astype(str))
            # Fit scaler
            self.scaler.fit(temp_df[self.feature_columns])
            
        return self
    
    def transform(self, df):
        """Transform the data using fitted preprocessor"""
        # Separate features and targets
        feature_df = df.drop(columns=self.target_columns, errors='ignore')
        target_df = df[self.target_columns] if all(col in df.columns for col in self.target_columns) else None
        
        # Handle missing values in numeric columns
        numeric_columns = feature_df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_columns and self.feature_columns:
            numeric_data = self.imputer.transform(feature_df[numeric_columns])
            feature_df[numeric_columns] = numeric_data
            
        # Encode categorical columns
        categorical_columns = feature_df.select_dtypes(include=['object']).columns.tolist()
        for col in categorical_columns:
            if col in self.label_encoders:
                # Handle unseen labels by mapping to -1 or most frequent
                try:
                    feature_df[col] = self.label_encoders[col].transform(feature_df[col].astype(str))
                except ValueError:
                    # For unseen labels, use the most frequent class (0)
                    feature_df[col] = 0
                    
        # Ensure we have all expected columns
        if self.feature_columns:
            # Select and order columns as fitted
            feature_df = feature_df.reindex(columns=self.feature_columns, fill_value=0)
            
            # Scale features
            if len(self.feature_columns) > 0:
                feature_df[self.feature_columns] = self.scaler.transform(feature_df[self.feature_columns])
                
        # Return processed features and targets
        if target_df is not None:
            return feature_df, target_df
        else:
            return feature_df
    
    def fit_transform(self, df):
        """Fit and transform in one step"""
        return self.fit(df).transform(df)

def load_and_preprocess_data(filepath):
    """Load and preprocess the lifestyle data"""
    # Load data
    df = pd.read_csv(filepath)
    
    # Initialize preprocessor
    preprocessor = LifestyleDataPreprocessor()
    
    # Preprocess data
    X, y = preprocessor.fit_transform(df)
    
    return X, y, preprocessor

def create_train_test_split(X, y, test_size=0.2, random_state=42):
    """Create train-test split"""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if len(y.shape) == 1 else None)