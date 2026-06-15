import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json

class BatchPredictor:
    def __init__(self):
        # Resolve paths relative to this script
        src_dir = Path(__file__).resolve().parent
        project_root = src_dir.parent
        models_dir = project_root / "models"
        
        model_path = models_dir / "iris_model.pkl"
        le_path = models_dir / "label_encoder.pkl"
        meta_path = models_dir / "model_metadata.json"
        
        if not model_path.exists() or not le_path.exists() or not meta_path.exists():
            raise FileNotFoundError("Missing model artifacts for batch prediction. Run train_model.py first.")
            
        self.model = joblib.load(model_path)
        self.label_encoder = joblib.load(le_path)
        with open(meta_path, "r") as f:
            self.metadata = json.load(f)
            
    def predict_dataframe(self, df):
        """Processes and predicts a DataFrame of features.
        
        Validates structure, rejects empty files, detects duplicates after normalization,
        restricts to 10,000 rows, runs best-model prediction, and generates status and warnings.
        """
        # 1. Empty file validation
        if df.empty:
            raise ValueError("The uploaded CSV file is empty and contains no records.")
            
        # 2. Maximum row validation (limit 10,000)
        if len(df) > 10000:
            raise ValueError(f"The uploaded CSV contains {len(df)} rows. The maximum limit allowed is 10,000 rows.")
            
        # 3. Column name normalization
        df = df.copy()
        df.columns = (
            df.columns
            .str.strip()
            .str.lower()
            .str.replace(" ", "_")
        )
        
        # 4. Duplicate column rejection
        if df.columns.duplicated().any():
            raise ValueError("Duplicate columns were detected after column-name normalization.")
            
        # 5. Required columns presence check
        required_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Uploaded CSV is missing required column(s): {missing}. Please check the headers.")
            
        # Standardize matching columns order
        df = df[required_cols]
        
        # 6. Force numeric conversions
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            
        # Check invalid values (NaN, Inf, or <= 0)
        invalid_mask = df[required_cols].isna().any(axis=1) | (df[required_cols] <= 0).any(axis=1)
        
        # Split valid and invalid
        valid_df = df[~invalid_mask].copy()
        invalid_df = df[invalid_mask].copy()
        
        # Run predictions using ONLY the selected best model (iris_model.pkl)
        if not valid_df.empty:
            pred_indices = self.model.predict(valid_df[required_cols])
            
            # Map probabilities using class mapping and classes_ safety check
            probs = self.model.predict_proba(valid_df[required_cols])
            
            predicted_species = []
            model_probabilities = []
            out_of_range_warnings = []
            
            ranges = self.metadata["feature_ranges"]
            
            for idx_row, row in enumerate(valid_df.itertuples(index=False)):
                pred_idx = pred_indices[idx_row]
                
                # Fetch probability cleanly using classes_
                row_probs = probs[idx_row]
                prob_mapped = {}
                for idx_class, encoded_class in enumerate(self.model.classes_):
                    sp_label = self.label_encoder.inverse_transform([encoded_class])[0]
                    prob_mapped[sp_label] = float(row_probs[idx_class])
                    
                sp_pred = self.label_encoder.inverse_transform([pred_idx])[0]
                row_prob = prob_mapped[sp_pred]
                
                predicted_species.append(sp_pred)
                model_probabilities.append(row_prob)
                
                # Calculate training range violations (Out-Of-Range Warnings)
                row_warnings = []
                for col in required_cols:
                    val = getattr(row, col)
                    feat_min = ranges[col]["min"]
                    feat_max = ranges[col]["max"]
                    if val < feat_min or val > feat_max:
                        row_warnings.append(f"{col} outside ({feat_min}-{feat_max})")
                
                if row_warnings:
                    out_of_range_warnings.append("; ".join(row_warnings))
                else:
                    out_of_range_warnings.append("")
            
            valid_df["prediction_status"] = "Success"
            valid_df["validation_error"] = ""
            valid_df["out_of_range_warning"] = out_of_range_warnings
            valid_df["predicted_species"] = predicted_species
            valid_df["model_probability"] = model_probabilities
            
        if not invalid_df.empty:
            invalid_df["prediction_status"] = "Failed"
            invalid_df["out_of_range_warning"] = ""
            
            # Keep failed outputs completely blank (None / empty string)
            invalid_df["predicted_species"] = ""
            invalid_df["model_probability"] = np.nan
            
            # Trace precise rejection reasons
            reasons = []
            for row in invalid_df.itertuples(index=False):
                row_reasons = []
                for col in required_cols:
                    val = getattr(row, col)
                    if pd.isna(val):
                        row_reasons.append(f"{col} is missing/non-numeric")
                    elif val <= 0:
                        row_reasons.append(f"{col} must be greater than zero (was {val})")
                reasons.append(", ".join(row_reasons))
            invalid_df["validation_error"] = reasons
            
        # Re-merge to maintain original order
        merged_df = pd.concat([valid_df, invalid_df]).sort_index()
        
        summary = {
            "total_rows": df.shape[0],
            "valid_rows": valid_df.shape[0],
            "invalid_rows": invalid_df.shape[0]
        }
        
        return merged_df, summary

if __name__ == "__main__":
    try:
        predictor = BatchPredictor()
        # Test valid / invalid / duplicate checks
        test_df = pd.DataFrame([
            [5.1, 3.5, 1.4, 0.2],
            [4.9, -1.0, 1.4, 0.2],
            [6.0, 3.0, 4.8, np.nan]
        ], columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
        res, stats = predictor.predict_dataframe(test_df)
        print("Success! Batch stats:", stats)
        print(res)
    except Exception as e:
        print("Test failed:", e)