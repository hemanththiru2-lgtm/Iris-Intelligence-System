import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
import platform
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def main():
    # Resolve directories relative to this script
    src_dir = Path(__file__).resolve().parent
    project_root = src_dir.parent
    
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    outputs_dir = project_root / "outputs"
    
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    
    cleaned_csv = processed_dir / "cleaned_iris.csv"
    if not cleaned_csv.exists():
        print(f"CRITICAL ERROR: Cleaned dataset not found at {cleaned_csv}. Run data_cleaning.py first!")
        return
        
    df = pd.read_csv(cleaned_csv)
    print(f"Loaded cleaned dataset with shape: {df.shape}")
    
    # Separate features and target
    feature_names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    X = df[feature_names]
    y_raw = df["species"]
    
    # Fit LabelEncoder dynamically
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    # Build class mapping
    class_mapping = {
        class_name: int(index)
        for index, class_name in enumerate(le.classes_)
    }
    print("Fitted class mapping:", class_mapping)
    
    # Create stratified train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train split size: {X_train.shape[0]} rows")
    print(f"Test split size: {X_test.shape[0]} rows")
    
    # Save train/test datasets for evaluation and similarity search (overwrites by default)
    X_train.to_csv(processed_dir / "X_train.csv", index=False)
    pd.DataFrame({"species_encoded": y_train}).to_csv(processed_dir / "y_train.csv", index=False)
    X_test.to_csv(processed_dir / "X_test.csv", index=False)
    pd.DataFrame({"species_encoded": y_test}).to_csv(processed_dir / "y_test.csv", index=False)
    print("Saved train and test splits to files.")
    
    # Fit and save similarity scaler on training features
    similarity_scaler = StandardScaler()
    similarity_scaler.fit(X_train)
    scaler_path = models_dir / "similarity_scaler.pkl"
    joblib.dump(similarity_scaler, scaler_path)
    print(f"Saved fitted similarity scaler to {scaler_path}")
    
    # Compute feature ranges dynamically on the training set
    feature_ranges = {}
    for col in feature_names:
        feature_ranges[col] = {
            "min": float(X_train[col].min()),
            "max": float(X_train[col].max())
        }
    print("Dynamically computed feature training ranges:", feature_ranges)
    
    # Initialize candidates
    candidates = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=500, random_state=42))
        ]),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    # Setup CV
    stratified_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    results = []
    trained_models = {}
    
    # Cross Validation
    for name, model in candidates.items():
        print(f"\nEvaluating {name} with 5-fold Stratified CV...")
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=stratified_cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=-1
        )
        
        cv_acc_mean = float(scores["test_accuracy"].mean())
        cv_acc_std = float(scores["test_accuracy"].std())
        cv_f1_mean = float(scores["test_f1_macro"].mean())
        cv_f1_std = float(scores["test_f1_macro"].std())
        
        print(f"  CV Accuracy:  {cv_acc_mean:.4f} ± {cv_acc_std:.4f}")
        print(f"  CV F1 Macro:  {cv_f1_mean:.4f} ± {cv_f1_std:.4f}")
        
        results.append({
            "model_name": name,
            "cv_accuracy_mean": cv_acc_mean,
            "cv_accuracy_std": cv_acc_std,
            "cv_f1_macro_mean": cv_f1_mean,
            "cv_f1_macro_std": cv_f1_std,
            "simplicity_rank": 1 if name == "Logistic Regression" else (2 if name == "Decision Tree" else 3)
        })
        
        # Fit model on the full training set
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Save individual model pkl file directly
        model_filename = name.lower().replace(" ", "_") + ".pkl"
        model_path = models_dir / model_filename
        joblib.dump(model, model_path)
        print(f"  Saved trained model to {model_path}")
        
    # Model Selection using explicit tie-breaking logic:
    # 1. Highest CV macro F1-score
    # 2. Highest CV Accuracy
    # 3. Lowest CV F1 std
    # 4. Simplicity Rank: Logistic Regression (1) > Decision Tree (2) > Random Forest (3)
    results_df = pd.DataFrame(results)
    sorted_df = results_df.sort_values(
        by=["cv_f1_macro_mean", "cv_accuracy_mean", "cv_f1_macro_std", "simplicity_rank"],
        ascending=[False, False, True, True]
    )
    
    best_row = sorted_df.iloc[0]
    best_model_name = best_row["model_name"]
    print(f"\nSelected Best Model: {best_model_name}")
    
    # Save the selected best model as iris_model.pkl directly (no manual file copying)
    best_model = trained_models[best_model_name]
    best_model_path = models_dir / "iris_model.pkl"
    joblib.dump(best_model, best_model_path)
    print(f"Saved selected best model to {best_model_path}")
    
    # Save label encoder
    le_path = models_dir / "label_encoder.pkl"
    joblib.dump(le, le_path)
    print(f"Saved LabelEncoder to {le_path}")
    
    # Evaluate the selected best model on the untouched test set (once)
    y_test_pred = best_model.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_test_pred))
    test_prec = float(precision_score(y_test, y_test_pred, average="macro", zero_division=0))
    test_rec = float(recall_score(y_test, y_test_pred, average="macro", zero_division=0))
    test_f1 = float(f1_score(y_test, y_test_pred, average="macro", zero_division=0))
    
    print("\n--- Final Test Metrics (Untouched Test Set) ---")
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"Precision: {test_prec:.4f}")
    print(f"Recall:    {test_rec:.4f}")
    print(f"F1 Macro:  {test_f1:.4f}")
    
    # Save metadata as JSON (no Joblib/Pickle for metadata)
    metadata = {
        "selected_model_name": best_model_name,
        "feature_names": feature_names,
        "class_names": list(le.classes_),
        "class_mapping": class_mapping,
        "cv_accuracy_mean": best_row["cv_accuracy_mean"],
        "cv_accuracy_std": best_row["cv_accuracy_std"],
        "cv_f1_mean": best_row["cv_f1_macro_mean"],
        "cv_f1_std": best_row["cv_f1_macro_std"],
        "test_accuracy": test_acc,
        "test_precision_macro": test_prec,
        "test_recall_macro": test_rec,
        "test_f1_macro": test_f1,
        "training_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "random_state": 42,
        "test_size": 0.20,
        "cv_folds": 5,
        "selection_metric": "cv_f1_macro_mean",
        "feature_ranges": feature_ranges,
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__
    }
    
    metadata_json_path = models_dir / "model_metadata.json"
    with open(metadata_json_path, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved JSON metadata to {metadata_json_path}")
    
    # Save comparison table outputs/model_comparison.csv
    # Column list: model_name, cv_accuracy_mean, cv_accuracy_std, cv_f1_macro_mean, cv_f1_macro_std, selected
    comparison_rows = []
    for r in results:
        comparison_rows.append({
            "model_name": r["model_name"],
            "cv_accuracy_mean": r["cv_accuracy_mean"],
            "cv_accuracy_std": r["cv_accuracy_std"],
            "cv_f1_macro_mean": r["cv_f1_macro_mean"],
            "cv_f1_macro_std": r["cv_f1_macro_std"],
            "selected": "Yes" if r["model_name"] == best_model_name else "No"
        })
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_csv_path = outputs_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)
    print(f"Saved comparison results to {comparison_csv_path}")

if __name__ == "__main__":
    main()
