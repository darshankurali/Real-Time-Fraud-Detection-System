
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import warnings
import os
warnings.filterwarnings('ignore')

class FraudDetectionSystem:
    """Enterprise-grade fraud detection with ensemble learning"""
    
    def __init__(self, contamination_rate=0.05):
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(contamination=contamination_rate, random_state=42, n_jobs=-1)
        self.gb_classifier = GradientBoostingClassifier(
            n_estimators=150, 
            learning_rate=0.1,
            max_depth=7,
            random_state=42,
            verbose=0
        )
        self.is_trained = False
        self.feature_names = None
    
    def load_and_prepare_data(self, filepath):
        """Load and preprocess credit card transaction data"""
        df = pd.read_csv(filepath)
        
        # Handle missing values
        df.fillna(df.median(numeric_only=True), inplace=True)
        
        # Feature engineering
        if 'Amount' in df.columns:
            df['log_amount'] = np.log1p(df['Amount'])
            df['amount_squared'] = df['Amount'] ** 2
        
        if 'Time' in df.columns:
            df['hour'] = (df['Time'] // 3600) % 24
            df['day_part'] = pd.cut(df['hour'], bins=4, labels=[0, 1, 2, 3])
        
        return df
    
    def train(self, X, y, test_size=0.2):
        """Train the fraud detection model with cross-validation"""
        self.feature_names = X.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Isolation Forest
        self.iso_forest.fit(X_train_scaled)
        
        # Train Gradient Boosting
        self.gb_classifier.fit(X_train_scaled, y_train)
        
        self.is_trained = True
        
        # Evaluate
        self._evaluate_on_split(X_test_scaled, y_test)
        
        return self
    
    def _evaluate_on_split(self, X_test, y_test):
        """Evaluate model on test set"""
        iso_pred = self.iso_forest.predict(X_test)
        gb_pred = self.gb_classifier.predict(X_test)
        
        ensemble_pred = ((iso_pred == -1) | (gb_pred == 1)).astype(int)
        
        print("\n" + "="*50)
        print("FRAUD DETECTION MODEL EVALUATION")
        print("="*50)
        print(f"\nTest Set Size: {len(y_test)}")
        print(f"Fraud Cases: {y_test.sum()} ({100*y_test.sum()/len(y_test):.2f}%)")
        print(f"\nClassification Report:\n{classification_report(y_test, ensemble_pred, target_names=['Legitimate', 'Fraud'])}")
        print(f"\nROC-AUC Score: {roc_auc_score(y_test, self.gb_classifier.predict_proba(X_test)[:, 1]):.4f}")
    
    def predict(self, X):
        """Predict fraud using ensemble approach"""
        if not self.is_trained:
            raise ValueError("Model not trained yet. Call train() first.")
        
        X_scaled = self.scaler.transform(X)
        
        iso_pred = self.iso_forest.predict(X_scaled)
        gb_pred = self.gb_classifier.predict(X_scaled)
        gb_proba = self.gb_classifier.predict_proba(X_scaled)[:, 1]
        
        ensemble_pred = ((iso_pred == -1) | (gb_pred == 1)).astype(int)
        
        return {
            'ensemble_prediction': ensemble_pred,
            'fraud_probability': gb_proba,
            'is_fraud': ensemble_pred == 1,
            'risk_level': self._calculate_risk_level(gb_proba)
        }
    
    def _calculate_risk_level(self, probabilities):
        """Calculate risk level (Low, Medium, High, Critical)"""
        return np.select(
            [probabilities < 0.3, probabilities < 0.6, probabilities < 0.8],
            ['Low', 'Medium', 'High'],
            default='Critical'
        )
    
    def save_model(self, filepath):
        """Save trained model"""
        joblib.dump({
            'scaler': self.scaler,
            'iso_forest': self.iso_forest,
            'gb_classifier': self.gb_classifier,
            'feature_names': self.feature_names
        }, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load pre-trained model"""
        models = joblib.load(filepath)
        self.scaler = models['scaler']
        self.iso_forest = models['iso_forest']
        self.gb_classifier = models['gb_classifier']
        self.feature_names = models['feature_names']
        self.is_trained = True
        return self

if __name__ == "__main__":
    print("Loading credit card data...")
    base_path = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_path, 'data', 'creditcard_sample.csv')
    df = pd.read_csv(data_path)
    
    # Prepare features
    feature_cols = [col for col in df.columns if col not in ['Class', 'Time', 'Amount']]
    X = df[[col for col in feature_cols if col in df.columns]]
    y = df['Class']
    
    # Train
    print("Training fraud detection system...")
    detector = FraudDetectionSystem()
    detector.train(X, y)
    
    # Save
    models_path = os.path.join(base_path, 'models', 'fraud_detector.pkl')
    detector.save_model(models_path)
    print("✓ Training complete!")
