import streamlit as st
import pandas as pd
import json
from pathlib import Path
import sys
import plotly.express as px

# Resolve paths
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.theme import apply_theme

@st.cache_data
def load_comparison_data(file_path):
    """Loads and caches model comparison CSV."""
    if Path(file_path).exists():
        return pd.read_csv(file_path)
    return None

@st.cache_data
def load_json_metadata(file_path):
    """Loads and caches JSON metadata."""
    if Path(file_path).exists():
        with open(file_path, "r") as f:
            return json.load(f)
    return None

@st.cache_data
def load_classification_report(file_path):
    """Loads and caches classification report txt."""
    if Path(file_path).exists():
        with open(file_path, "r") as f:
            return f.read()
    return None

def main():
    st.set_page_config(
        page_title="Model Performance - Iris Intelligence",
        page_icon="🏆",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    apply_theme()
    
    st.markdown("<h2 style='color: #6C63FF; font-family: Outfit;'>🏆 Model Performance & Selection</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8c8fa3; margin-bottom: 30px;'>Review the cross-validation comparisons and final test metrics on untouched data.</p>", unsafe_allow_html=True)
    
    project_root = Path(__file__).resolve().parents[1]
    comparison_csv = project_root / "outputs" / "model_comparison.csv"
    metadata_json = project_root / "models" / "model_metadata.json"
    report_txt = project_root / "outputs" / "classification_report.txt"
    matrix_png = project_root / "outputs" / "confusion_matrix.png"
    
    df_compare = load_comparison_data(comparison_csv)
    metadata = load_json_metadata(metadata_json)
    report_content = load_classification_report(report_txt)
    
    if df_compare is None or metadata is None:
        st.warning(
            "⚠️ **Evaluation Results Missing:** The model performance outputs could not be loaded. "
            "Please run the pipeline training scripts (`python src/train_model.py && python src/evaluate_model.py`) to generate comparison logs."
        )
        return
        
    best_model_name = metadata.get("selected_model_name", "Logistic Regression")
    
    # Page layout
    col_left, col_right = st.columns([3, 2])
    
    with col_left:
        # Section 1: Cross-Validation Metrics Comparison
        st.markdown("<div class='glass-card'><h4>⚔️ Cross-Validation Comparisons (All Models)</h4>", unsafe_allow_html=True)
        st.write("Models are compared using 5-fold Stratified Cross-Validation on the training set (80% split). The best model is selected based on the highest mean CV F1 Macro score.")
        
        # Display comparison table
        st.dataframe(df_compare, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Plotly Model Comparison Chart
        st.markdown("<div class='glass-card'><h4>📊 Cross-Validation F1-Score Comparisons</h4>", unsafe_allow_html=True)
        fig_compare = px.bar(
            df_compare,
            x="model_name",
            y="cv_f1_macro_mean",
            error_y="cv_f1_macro_std",
            color="selected",
            color_discrete_map={"Yes": "#6C63FF", "No": "#4e4e5e"},
            labels={
                "model_name": "Model",
                "cv_f1_macro_mean": "Mean CV F1 Macro",
                "selected": "Selected Best"
            },
            template="plotly_dark"
        )
        fig_compare.update_layout(
            margin=dict(l=20, r=20, t=10, b=20),
            height=280,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_compare, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Section 3: Final Classification Report
        if report_content:
            st.markdown("<div class='glass-card'><h4>📝 Classification Report (Untouched Test Set)</h4>", unsafe_allow_html=True)
            st.text(report_content)
            st.markdown("</div>", unsafe_allow_html=True)
            
    with col_right:
        # Section 2: Best Model Card with metrics
        st.markdown("<div class='glass-card' style='border: 1px solid rgba(108, 99, 255, 0.4); background: rgba(108, 99, 255, 0.02);'>", unsafe_allow_html=True)
        st.markdown(f"<h3>🥇 Selected Best Model</h3>", unsafe_allow_html=True)
        st.markdown(f"<p style='font-size: 1.35rem; font-weight: 700; color: #6C63FF; margin-top: -5px;'>{best_model_name}</p>", unsafe_allow_html=True)
        
        st.markdown("##### 🔍 Cross-Validation Selection Metrics")
        st.markdown(f"- **Mean CV F1 Macro:** {metadata.get('cv_f1_mean', 0.0):.4f} (± {metadata.get('cv_f1_std', 0.0):.4f})")
        st.markdown(f"- **Mean CV Accuracy:** {metadata.get('cv_accuracy_mean', 0.0):.4f} (± {metadata.get('cv_accuracy_std', 0.0):.4f})")
        st.markdown(f"- **Folds:** {metadata.get('cv_folds', 5)}")
        
        st.write("")
        st.markdown("##### 🎯 Final Untouched Test Set Metrics")
        st.markdown(f"- **Final Test Accuracy:** {metadata.get('test_accuracy', 0.0):.2%}")
        st.markdown(f"- **Final Test F1-Macro:** {metadata.get('test_f1_macro', 0.0):.2%}")
        st.markdown(f"- **Final Test Precision (Macro):** {metadata.get('test_precision_macro', 0.0):.2%}")
        st.markdown(f"- **Final Test Recall (Macro):** {metadata.get('test_recall_macro', 0.0):.2%}")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Confusion Matrix Section
        if matrix_png.exists():
            st.markdown("<div class='glass-card'><h4>🎯 Confusion Matrix Image</h4>", unsafe_allow_html=True)
            st.image(str(matrix_png), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Metric Definitions Section
        st.markdown("<div class='glass-card'><h4>💡 Metric Definitions</h4>", unsafe_allow_html=True)
        st.markdown(
            "<ul>"
            "<li><b>Accuracy:</b> The total percentage of correct class predictions out of all samples.</li>"
            "<li><b>Precision (Macro):</b> Shows how clean the class predictions are (out of all samples labeled Setosa, how many were actually Setosa).</li>"
            "<li><b>Recall (Macro):</b> Indicates how well the model finds all instances of a class (out of all actual Setosa flowers, how many did the model identify).</li>"
            "<li><b>F1-Score (Macro):</b> The harmonic mean of precision and recall. It is the primary metric used for multi-class tie-breaking.</li>"
            "</ul>",
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)
        
    # Footer
    st.markdown(
        "<div class='footer-text'>"
        "Iris Intelligence System • Model Performance"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
