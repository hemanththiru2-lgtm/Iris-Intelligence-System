import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    # Resolve directories relative to this script
    src_dir = Path(__file__).resolve().parent
    project_root = src_dir.parent
    
    processed_csv = project_root / "data" / "processed" / "cleaned_iris.csv"
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    
    if not processed_csv.exists():
        print(f"CRITICAL ERROR: Cleaned dataset not found at {processed_csv}. Please run data_cleaning.py first!")
        return
        
    df = pd.read_csv(processed_csv)
    print(f"Loaded cleaned dataset with shape: {df.shape}")
    
    # 1. Species distribution count chart
    plt.figure(figsize=(6, 4))
    species_counts = df["species"].value_counts()
    colors = ["#4A90E2", "#50E3C2", "#F5A623"]
    species_counts.plot(kind="bar", color=colors[:len(species_counts)], edgecolor="black")
    plt.title("Species Distribution Count", fontsize=12, fontweight="bold")
    plt.xlabel("Species", fontsize=10)
    plt.ylabel("Count", fontsize=10)
    plt.xticks(rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plot_path1 = outputs_dir / "species_distribution.png"
    plt.savefig(plot_path1, dpi=150)
    plt.close()
    print(f"Saved: {plot_path1}")
    
    # 2. Feature histogram (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    colors_hist = ["#5c7bd9", "#7a5cd9", "#d95c7b", "#d9bd5c"]
    
    for i, feature in enumerate(features):
        ax = axes[i // 2, i % 2]
        ax.hist(df[feature], bins=15, color=colors_hist[i], edgecolor="black", alpha=0.8)
        ax.set_title(f"Distribution of {feature.replace('_', ' ').title()}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Value (cm)", fontsize=9)
        ax.set_ylabel("Frequency", fontsize=9)
        ax.grid(linestyle="--", alpha=0.5)
        
    plt.tight_layout()
    plot_path2 = outputs_dir / "feature_distribution.png"
    plt.savefig(plot_path2, dpi=150)
    plt.close()
    print(f"Saved: {plot_path2}")
    
    # 3. Sepal length by species boxplot
    plt.figure(figsize=(6, 4))
    data_to_plot = [df[df["species"] == sp]["sepal_length"] for sp in df["species"].unique()]
    plt.boxplot(data_to_plot, tick_labels=df["species"].unique(), patch_artist=True,
                boxprops=dict(facecolor="#4A90E2", color="black"),
                medianprops=dict(color="red", linewidth=1.5))
    plt.title("Sepal Length Distribution by Species", fontsize=12, fontweight="bold")
    plt.xlabel("Species", fontsize=10)
    plt.ylabel("Sepal Length (cm)", fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plot_path3 = outputs_dir / "sepal_length_by_species.png"
    plt.savefig(plot_path3, dpi=150)
    plt.close()
    print(f"Saved: {plot_path3}")
    
    # 4. Petal length by species boxplot
    plt.figure(figsize=(6, 4))
    data_to_plot_petal = [df[df["species"] == sp]["petal_length"] for sp in df["species"].unique()]
    plt.boxplot(data_to_plot_petal, tick_labels=df["species"].unique(), patch_artist=True,
                boxprops=dict(facecolor="#50E3C2", color="black"),
                medianprops=dict(color="red", linewidth=1.5))
    plt.title("Petal Length Distribution by Species", fontsize=12, fontweight="bold")
    plt.xlabel("Species", fontsize=10)
    plt.ylabel("Petal Length (cm)", fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plot_path4 = outputs_dir / "petal_length_by_species.png"
    plt.savefig(plot_path4, dpi=150)
    plt.close()
    print(f"Saved: {plot_path4}")
    
    # 5. Correlation matrix heatmap
    plt.figure(figsize=(6, 5))
    corr_matrix = df[features].corr()
    im = plt.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im)
    plt.xticks(range(len(features)), [f.replace("_", " ").title() for f in features], rotation=45)
    plt.yticks(range(len(features)), [f.replace("_", " ").title() for f in features])
    plt.title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
    
    # Annotate matrix values
    for i in range(len(features)):
        for j in range(len(features)):
            val = corr_matrix.iloc[i, j]
            color = "white" if abs(val) > 0.5 else "black"
            plt.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontweight="bold")
            
    plt.tight_layout()
    plot_path5 = outputs_dir / "correlation_matrix.png"
    plt.savefig(plot_path5, dpi=150)
    plt.close()
    print(f"Saved: {plot_path5}")
    
    # 6. Petal length vs width scatter plot
    plt.figure(figsize=(6, 4))
    species_list = df["species"].unique()
    scatter_colors = {"Iris-setosa": "#FF5A5F", "Iris-versicolor": "#3B5998", "Iris-virginica": "#00A699"}
    
    for species in species_list:
        sub_df = df[df["species"] == species]
        plt.scatter(sub_df["petal_length"], sub_df["petal_width"],
                    label=species, color=scatter_colors[species], edgecolors="black", alpha=0.8, s=50)
        
    plt.title("Petal Length vs Petal Width", fontsize=12, fontweight="bold")
    plt.xlabel("Petal Length (cm)", fontsize=10)
    plt.ylabel("Petal Width (cm)", fontsize=10)
    plt.legend()
    plt.grid(linestyle="--", alpha=0.5)
    plt.tight_layout()
    plot_path6 = outputs_dir / "petal_length_vs_width.png"
    plt.savefig(plot_path6, dpi=150)
    plt.close()
    print(f"Saved: {plot_path6}")

if __name__ == "__main__":
    main()
