import streamlit as st
import pandas as pd
import json
from pathlib import Path
import sys

# Append parent directory to path to import theme
sys.path.append(str(Path(__file__).resolve().parent))
from src.theme import apply_theme

@st.cache_data
def load_cleaned_data(file_path):
    """Cached function to load cleaned data."""
    if Path(file_path).exists():
        return pd.read_csv(file_path)
    return None

@st.cache_data
def load_json_metadata(file_path):
    """Cached function to load JSON metadata."""
    if Path(file_path).exists():
        with open(file_path, "r") as f:
            return json.load(f)
    return None

def main():
    st.set_page_config(
        page_title="Iris Intelligence System",
        page_icon="🌸",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Apply custom dark-mode theme
    apply_theme()
    
    st.markdown("<h1 class='main-title'>Iris Intelligence System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 1.15rem; color: #8c8fa3; margin-bottom: 30px;'>Classification, Reliability and Similarity Analysis</p>", unsafe_allow_html=True)
    
    # Define paths
    project_root = Path(__file__).resolve().parent
    cleaned_csv = project_root / "data" / "processed" / "cleaned_iris.csv"
    metadata_json = project_root / "models" / "model_metadata.json"
    
    # Load cached files
    df = load_cleaned_data(cleaned_csv)
    metadata = load_json_metadata(metadata_json)
    
    pipeline_ready = (df is not None) and (metadata is not None)
    
    if not pipeline_ready:
        st.warning(
            "⚠️ **System Pipeline Initializing:** The model files and metadata JSON are currently missing from the workspace. "
            "Please execute the backend training pipeline scripts to populate these cards with live results."
        )
        # Placeholder fallback values to keep layout active
        total_records = 150
        num_features = 4
        num_species = 3
        best_model_name = "Logistic Regression"
        best_model_f1 = 0.9667
    else:
        total_records = df.shape[0]
        num_features = len(metadata.get("feature_names", ["sepal_length", "sepal_width", "petal_length", "petal_width"]))
        num_species = len(metadata.get("class_names", ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]))
        best_model_name = metadata.get("selected_model_name", "Logistic Regression")
        best_model_f1 = metadata.get("cv_f1_mean", 0.9667)
        
    # Section 1: Dashboard Metrics
    st.markdown("### 📊 Live System Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-label'>Total Records</div>"
            f"<div class='metric-val'>{total_records}</div>"
            f"<div style='font-size: 0.8rem; color: #575766;'>After duplicate cleaning</div>"
            f"</div>",
            unsafe_allow_html=True
        )
        
    with col2:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-label'>Input Features</div>"
            f"<div class='metric-val'>{num_features}</div>"
            f"<div style='font-size: 0.8rem; color: #575766;'>Sepal & Petal Dimensions</div>"
            f"</div>",
            unsafe_allow_html=True
        )
        
    with col3:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-label'>Target Species</div>"
            f"<div class='metric-val'>{num_species}</div>"
            f"<div style='font-size: 0.8rem; color: #575766;'>Class labels</div>"
            f"</div>",
            unsafe_allow_html=True
        )
        
    with col4:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-label'>Selected Model CV F1</div>"
            f"<div class='metric-val'>{best_model_f1:.2%}</div>"
            f"<div style='font-size: 0.8rem; color: #575766;'>{best_model_name}</div>"
            f"</div>",
            unsafe_allow_html=True
        )
        
    st.write("")
    
    col_left, col_right = st.columns([3, 2])
    
    with col_left:
        st.markdown(
            "<div class='glass-card'>"
            "<h3>🌸 Welcome to Iris Intelligence</h3>"
            "<p>The <b>Iris Intelligence System</b> is an end-to-end Machine Learning web application designed to identify flower species based on physical characteristics. "
            "It incorporates three separate classifiers (Logistic Regression, Decision Tree, and Random Forest) to provide predictions with transparency:</p>"
            "<ul>"
            "<li><b>Three-Model Agreement:</b> Displays prediction outputs and probabilities mapped safely for each model.</li>"
            "<li><b>Rule-Based Reliability:</b> Combines model predictions, probability thresholds, and training distribution boundaries to flag prediction limitations.</li>"
            "<li><b>Similarity Analysis:</b> Finds similar training flowers using Euclidean distance in standardized feature space to explain prediction contexts.</li>"
            "</ul>"
            "<p>Use the sidebar navigation to explore dataset statistics, visualize feature relationships, check training reports, or run individual predictions and batch uploads.</p>"
            "</div>",
            unsafe_allow_html=True
        )
        
        # Section: Workflow Timeline
        st.markdown("### ⚙️ Machine Learning Pipeline Workflow")
        st.markdown(
            "<div style='margin-bottom: 25px; padding: 15px; background: rgba(255,255,255,0.02); border-radius: 12px; border: 1px solid rgba(255,255,255,0.05); text-align: center;'>"
            "<span class='flow-step'>1. Raw Dataset (IRIS.csv)</span>"
            "<span class='flow-arrow'>➔</span>"
            "<span class='flow-step'>2. Validate & Clean</span>"
            "<span class='flow-arrow'>➔</span>"
            "<span class='flow-step'>3. 5-Fold Stratified CV</span>"
            "<span class='flow-arrow'>➔</span>"
            "<span class='flow-step'>4. Evaluate test set</span>"
            "<span class='flow-arrow'>➔</span>"
            "<span class='flow-step'>5. Deploy System</span>"
            "</div>",
            unsafe_allow_html=True
        )
        
    with col_right:
        st.markdown(
            "<div class='glass-card' style='height: 100%;'>"
            "<h3>💡 Target Species Reference</h3>"
            "<div style='margin-bottom: 12px;'>"
            "<b>1. Iris Setosa</b><br>"
            "<span style='color: #8c8fa3; font-size: 0.9rem;'>Typically has small, narrow petals and wide sepals. Setosa is visually very distinct from the other two species and is linearly separable.</span>"
            "</div>"
            "<div style='margin-bottom: 12px;'>"
            "<b>2. Iris Versicolor</b><br>"
            "<span style='color: #8c8fa3; font-size: 0.9rem;'>Features medium-sized petals and sepals. It represents the intermediate class, sharing overlapping dimensions with Virginica.</span>"
            "</div>"
            "<div style='margin-bottom: 20px;'>"
            "<b>3. Iris Virginica</b><br>"
            "<span style='color: #8c8fa3; font-size: 0.9rem;'>Features the largest, longest petals and sepals. It represents the upper end of the measurements scale.</span>"
            "</div>"
            "<div style='background-color: rgba(108, 99, 255, 0.05); border: 1px solid rgba(108, 99, 255, 0.2); border-radius: 8px; padding: 12px;'>"
            "<b>⚠️ Notice on System Limitations</b><br>"
            "<span style='color: #8c8fa3; font-size: 0.82rem;'>This system is built using the small Iris dataset and is intended for machine-learning demonstration and education. It is not designed for real-world botanical identification from images.</span>"
            "</div>"
            "</div>",
            unsafe_allow_html=True
        )

    # Footer
    st.markdown(
        "<div class='footer-text'>"
        "Iris Intelligence System • Built with Streamlit, Scikit-learn, and Plotly"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
