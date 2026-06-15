import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json

class IrisPredictor:
    def __init__(self):
        # Resolve paths relative to this script
        src_dir = Path(__file__).resolve().parent
        project_root = src_dir.parent
        models_dir = project_root / "models"
        
        self.models = {}
        model_names = ["logistic_regression", "decision_tree", "random_forest", "iris_model"]
        
        # Check if model folder exists
        if not models_dir.exists():
            raise FileNotFoundError(f"Models directory not found at {models_dir}. Run train_model.py first.")
            
        # Load all models
        for m_name in model_names:
            p = models_dir / f"{m_name}.pkl"
            if p.exists():
                friendly_name = m_name.replace("_", " ").title()
                self.models[friendly_name] = joblib.load(p)
            else:
                raise FileNotFoundError(f"Model file not found at {p}. Run train_model.py first.")
                
        # Load encoder and JSON metadata
        le_path = models_dir / "label_encoder.pkl"
        meta_path = models_dir / "model_metadata.json"
        
        if not le_path.exists() or not meta_path.exists():
            raise FileNotFoundError("Missing encoder or metadata file in models/. Run train_model.py first.")
            
        self.label_encoder = joblib.load(le_path)
        with open(meta_path, "r") as f:
            self.metadata = json.load(f)
            
    def validate_inputs(self, sepal_length, sepal_width, petal_length, petal_width):
        """Strict validation of numerical inputs."""
        inputs = {
            "sepal_length": sepal_length,
            "sepal_width": sepal_width,
            "petal_length": petal_length,
            "petal_width": petal_width
        }
        for name, value in inputs.items():
            if not np.isfinite(value):
                raise ValueError("All measurements must be finite numbers.")
            if value <= 0:
                raise ValueError("All measurements must be finite numbers greater than zero.")
                
    def check_ranges(self, sepal_length, sepal_width, petal_length, petal_width):
        """Checks if measurements are within observed training ranges."""
        inputs = {
            "sepal_length": sepal_length,
            "sepal_width": sepal_width,
            "petal_length": petal_length,
            "petal_width": petal_width
        }
        ranges = self.metadata["feature_ranges"]
        out_of_range_features = []
        
        for feat, val in inputs.items():
            feat_min = ranges[feat]["min"]
            feat_max = ranges[feat]["max"]
            if val < feat_min or val > feat_max:
                out_of_range_features.append((feat, val, feat_min, feat_max))
                
        return out_of_range_features

    def predict(self, sepal_length, sepal_width, petal_length, petal_width):
        """Runs predictions on all models, checks mapping safety, and evaluates reliability."""
        # Validate inputs
        self.validate_inputs(sepal_length, sepal_width, petal_length, petal_width)
        
        # Verify training range violations
        out_of_range = self.check_ranges(sepal_length, sepal_width, petal_length, petal_width)
        num_out_of_range = len(out_of_range)
        
        # Format input as a DataFrame
        input_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        input_df = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]], columns=input_cols)
        
        base_models = ["Logistic Regression", "Decision Tree", "Random Forest"]
        predictions = {}
        probabilities = {}
        
        for model_name in base_models:
            model = self.models[model_name]
            pred_idx = model.predict(input_df)[0]
            
            # Retrieve probability list
            probs = model.predict_proba(input_df)[0]
            
            # Map probabilities using model.classes_ and decode labels dynamically
            class_probs_mapped = {}
            for idx_in_classes, encoded_class in enumerate(model.classes_):
                species_name = self.label_encoder.inverse_transform([encoded_class])[0]
                class_probs_mapped[species_name] = float(probs[idx_in_classes])
                
            # Inverse transform the predicted index to label
            pred_species = self.label_encoder.inverse_transform([pred_idx])[0]
            
            predictions[model_name] = pred_species
            probabilities[model_name] = class_probs_mapped[pred_species]
            
        # Get selected best model predictions (official prediction)
        best_model_key = self.metadata["selected_model_name"]
        official_species = predictions[best_model_key]
        official_prob = probabilities[best_model_key]
        
        # Calculate agreement relative to the official prediction
        matching_count = sum(1 for m, p in predictions.items() if p == official_species)
        
        # Reliability Determination rules:
        # High: Official prediction probability >= 80% AND all 3 models agree AND 0 features outside range
        # Medium: Official prediction probability >= 60% AND at least 2 models agree AND at most 1 feature outside range
        # Low: Any other situation
        
        checks = []
        if matching_count == 3:
            checks.append("✓ All three models agree with the official prediction")
        else:
            checks.append(f"⚠ Minor disagreement ({matching_count}/3 models match official prediction)")
            
        if num_out_of_range == 0:
            checks.append("✓ Input is within the training range")
        else:
            checks.append(f"⚠ {num_out_of_range} input value(s) outside training range")
            
        if official_prob >= 0.80:
            checks.append(f"✓ Best model probability is high ({official_prob:.2%})")
        elif official_prob >= 0.60:
            checks.append(f"⚠ Best model probability is moderate ({official_prob:.2%})")
        else:
            checks.append(f"✗ Best model probability is low ({official_prob:.2%})")
            
        if official_prob >= 0.80 and matching_count == 3 and num_out_of_range == 0:
            reliability = "High"
        elif official_prob >= 0.60 and matching_count >= 2 and num_out_of_range <= 1:
            reliability = "Medium"
        else:
            reliability = "Low"
            
        # Format predictions table for user view
        predictions_table = {
            "Model": list(predictions.keys()),
            "Prediction": list(predictions.values()),
            "Model probability": [float(probabilities[m]) for m in predictions.keys()]
        }
            
        return {
            "official_prediction": official_species,
            "official_probability": official_prob,
            "best_model_name": best_model_key,
            "agreement_score": f"{matching_count}/3",
            "agreement_count": matching_count,
            "predictions_table": predictions_table,
            "reliability_level": reliability,
            "reliability_checks": checks,
            "out_of_range": out_of_range,
            "disclaimer": "Reliability is a rule-based indicator, not a statistical confidence guarantee."
        }

if __name__ == "__main__":
    try:
        predictor = IrisPredictor()
        res = predictor.predict(5.1, 3.5, 1.4, 0.2)
        print("Success! Prediction test results:")
        print(f"Prediction: {res['official_prediction']} (Prob: {res['official_probability']:.4f})")
        print(f"Agreement: {res['agreement_score']}, Reliability: {res['reliability_level']}")
    except Exception as e:
        print("Error/Initialization test failed:", e)
