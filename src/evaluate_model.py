import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

def main():
    # Resolve directories relative to this script
    src_dir = Path(__file__).resolve().parent
    project_root = src_dir.parent
    
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    outputs_dir = project_root / "outputs"
    
    X_test_path = processed_dir / "X_test.csv"
    y_test_path = processed_dir / "y_test.csv"
    model_path = models_dir / "iris_model.pkl"
    le_path = models_dir / "label_encoder.pkl"
    
    # Check if necessary files exist
    missing_files = [p for p in [X_test_path, y_test_path, model_path, le_path] if not p.exists()]
    if missing_files:
        print(f"CRITICAL ERROR: Missing files for evaluation: {[str(p) for p in missing_files]}. Run train_model.py first!")
        return
        
    # Load model and encoder
    model = joblib.load(model_path)
    le = joblib.load(le_path)
    
    # Load test set
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path)["species_encoded"]
    
    print(f"Loaded test set with {X_test.shape[0]} rows.")
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Generate Classification Report (uses target names and zero_division=0)
    print("Generating Classification Report...")
    report_str = classification_report(
        y_test,
        y_pred,
        target_names=list(le.classes_),
        zero_division=0
    )
    print("\n--- Classification Report ---")
    print(report_str)
    
    report_txt_path = outputs_dir / "classification_report.txt"
    with open(report_txt_path, "w") as f:
        f.write(report_str)
    print(f"Saved classification report to {report_txt_path}")
    
    # Generate and Plot Confusion Matrix
    print("Generating Confusion Matrix...")
    cm = confusion_matrix(y_test, y_pred)
    
    # Use ConfusionMatrixDisplay from sklearn.metrics
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(le.classes_))
    
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap="Blues", ax=ax, xticks_rotation=0)
    plt.title("Confusion Matrix (Untouched Test Set)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    
    cm_path = outputs_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix plot to {cm_path}")

if __name__ == "__main__":
    main()
