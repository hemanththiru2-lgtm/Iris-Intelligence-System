import pandas as pd
import numpy as np
from pathlib import Path
import shutil
import sys

def main():
    # Resolve directories relative to this script
    src_dir = Path(__file__).resolve().parent
    project_root = src_dir.parent
    
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    
    # Ensure folders exist
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    source_csv = project_root / "IRIS.csv"
    raw_csv = raw_dir / "Iris.csv"
    processed_csv = processed_dir / "cleaned_iris.csv"
    
    print("Step 1: Dataset Copying Check")
    if not raw_csv.exists():
        if source_csv.exists():
            shutil.copy(source_csv, raw_csv)
            print(f"Copied {source_csv} to {raw_csv}")
        else:
            raise FileNotFoundError(
                "IRIS.csv was not found in the project root or data/raw folder."
            )
    else:
        print(f"Raw dataset already exists at {raw_csv}, skipping copy.")
        
    print("\nStep 2: Load Dataset")
    df = pd.read_csv(raw_csv)
    initial_shape = df.shape
    print(f"Loaded dataset with shape: {initial_shape}")
    
    # Check for Id column and drop if present
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
        print("Dropped 'Id' column.")
    elif "id" in df.columns:
        df = df.drop(columns=["id"])
        print("Dropped 'id' column.")
        
    # Rename columns to snake_case
    rename_dict = {}
    for col in df.columns:
        clean_name = col.strip().lower()
        if "sepallength" in clean_name:
            rename_dict[col] = "sepal_length"
        elif "sepalwidth" in clean_name:
            rename_dict[col] = "sepal_width"
        elif "petallength" in clean_name:
            rename_dict[col] = "petal_length"
        elif "petalwidth" in clean_name:
            rename_dict[col] = "petal_width"
        elif "species" in clean_name:
            rename_dict[col] = "species"
        else:
            rename_dict[col] = clean_name
            
    df = df.rename(columns=rename_dict)
    print(f"Renamed columns to: {list(df.columns)}")
    
    # Explicit validation of columns
    required_columns = {"sepal_length", "sepal_width", "petal_length", "petal_width", "species"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )
    print("Column validation passed.")
    
    # Normalize species values first
    df["species"] = df["species"].astype(str).str.strip()
    
    # Validate expected species classes (raise error on unexpected species)
    expected_species = {"Iris-setosa", "Iris-versicolor", "Iris-virginica"}
    unique_species_in_df = set(df["species"].unique())
    invalid_species = unique_species_in_df - expected_species
    if invalid_species:
        raise ValueError(
            f"Dataset contains unexpected species values: {sorted(invalid_species)}. Expected only: {sorted(expected_species)}"
        )
    print("Species validation passed.")
    
    # Convert numerical features to numeric (coerce errors to NaN)
    numeric_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        
    # Find invalid rows (NaNs or <= 0 values)
    invalid_mask = df[numeric_cols].isna().any(axis=1) | (df[numeric_cols] <= 0).any(axis=1)
    invalid_rows = df[invalid_mask]
    invalid_count = invalid_rows.shape[0]
    
    if invalid_count > 0:
        print(f"\n[WARNING] Found {invalid_count} rows with invalid numeric values (NaNs or <= 0):")
        print(invalid_rows)
        # Drop invalid rows
        df = df[~invalid_mask]
        print(f"Removed {invalid_count} invalid numeric rows.")
    else:
        print("No invalid numeric rows found.")
        
    # Check and remove duplicates
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        duplicate_rows = df[df.duplicated(keep=False)]
        print(f"\n[INFO] Found {duplicate_count} duplicate rows. Preview of duplicates:")
        print(duplicate_rows.head())
        df = df.drop_duplicates()
        print(f"Removed duplicates. Dataset size reduced from {initial_shape[0] - invalid_count} to {df.shape[0]}.")
    else:
        print("No duplicate rows found.")
        
    # Final check
    print(f"\nFinal cleaned dataset shape: {df.shape}")
    
    # Save cleaned data
    df.to_csv(processed_csv, index=False)
    print(f"Saved cleaned dataset to: {processed_csv}")

if __name__ == "__main__":
    main()
