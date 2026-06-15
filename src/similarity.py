import pandas as pd
import numpy as np
from pathlib import Path
import joblib

class SimilarFlowerFinder:
    def __init__(self):
        # Resolve paths relative to this script
        src_dir = Path(__file__).resolve().parent
        project_root = src_dir.parent
        processed_dir = project_root / "data" / "processed"
        models_dir = project_root / "models"
        
        self.X_train_path = processed_dir / "X_train.csv"
        self.y_train_path = processed_dir / "y_train.csv"
        self.le_path = models_dir / "label_encoder.pkl"
        self.scaler_path = models_dir / "similarity_scaler.pkl"
        
        # Load training set, label encoder, and pre-fitted scaler
        if not self.X_train_path.exists() or not self.y_train_path.exists() or not self.le_path.exists() or not self.scaler_path.exists():
            raise FileNotFoundError("Missing training files, label encoder, or similarity scaler to search similarity. Run train_model.py first.")
            
        self.X_train = pd.read_csv(self.X_train_path)
        self.y_train = pd.read_csv(self.y_train_path)["species_encoded"]
        self.label_encoder = joblib.load(self.le_path)
        self.scaler = joblib.load(self.scaler_path)
        
        # Pre-scale the entire training set
        self.X_train_scaled = self.scaler.transform(self.X_train)
        
    def find_similar(self, sepal_length, sepal_width, petal_length, petal_width, k=5):
        """Finds the k closest training records using Euclidean distance in standardized feature space."""
        # Scale the query input using a DataFrame with columns to match feature names
        query = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=list(self.X_train.columns)
        )
        query_scaled = self.scaler.transform(query)
        
        # Calculate Euclidean distances to all training samples (standardized space)
        distances = np.sqrt(np.sum((self.X_train_scaled - query_scaled) ** 2, axis=1))
        
        # Get indices of k smallest distances
        nearest_indices = np.argsort(distances)[:k]
        
        results = []
        for rank, idx in enumerate(nearest_indices, 1):
            species_encoded = self.y_train.iloc[idx]
            species_name = self.label_encoder.inverse_transform([species_encoded])[0]
            
            original_row = self.X_train.iloc[idx]
            dist_val = float(distances[idx])
            
            results.append({
                "Rank": rank,
                "Species": species_name,
                "Distance": dist_val,  # Unrounded float (round only for display in UI)
                "Sepal L": float(original_row["sepal_length"]),
                "Sepal W": float(original_row["sepal_width"]),
                "Petal L": float(original_row["petal_length"]),
                "Petal W": float(original_row["petal_width"])
            })
            
        # Build explanation text
        species_counts = {}
        for r in results:
            sp = r["Species"]
            species_counts[sp] = species_counts.get(sp, 0) + 1
            
        dominant_species = max(species_counts, key=species_counts.get)
        dominant_count = species_counts[dominant_species]
        
        explanation = f"{dominant_count} of the {k} most similar flowers are {dominant_species}."
        note = "Distance is calculated in standardized feature space (where feature mean=0 and variance=1). Smaller distance means a more similar flower."
        
        return pd.DataFrame(results), explanation, note

if __name__ == "__main__":
    try:
        finder = SimilarFlowerFinder()
        df, exp, nt = finder.find_similar(5.1, 3.5, 1.4, 0.2)
        print("Success! Nearest neighbors:")
        print(df)
        print("Explanation:", exp)
        print("Note:", nt)
    except Exception as e:
        print("Error/Initialization test failed:", e)
