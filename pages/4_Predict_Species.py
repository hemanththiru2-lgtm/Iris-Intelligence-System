import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
import sys

# Resolve paths to import src modules
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.predict import IrisPredictor
from src.similarity import SimilarFlowerFinder
from src.theme import apply_theme

# Cache loading model artifacts
@st.cache_resource
def load_predictor_artifacts():
    """Caches predictor artifacts (all models & label encoder)."""
    return IrisPredictor()

@st.cache_resource
def load_similarity_artifacts():
    """Caches similarity search artifacts (scaler & labels)."""
    return SimilarFlowerFinder()

# Callbacks for sample values
def load_setosa_sample():
    st.session_state.sepal_length = 5.1
    st.session_state.sepal_width = 3.5
    st.session_state.petal_length = 1.4
    st.session_state.petal_width = 0.2

def load_versicolor_sample():
    st.session_state.sepal_length = 6.0
    st.session_state.sepal_width = 2.9
    st.session_state.petal_length = 4.5
    st.session_state.petal_width = 1.5

def load_virginica_sample():
    st.session_state.sepal_length = 6.5
    st.session_state.sepal_width = 3.0
    st.session_state.petal_length = 5.8
    st.session_state.petal_width = 2.2

def main():
    st.set_page_config(
        page_title="Predict Species - Iris Intelligence",
        page_icon="🌸",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    apply_theme()
    
    st.markdown("<h2 style='color: #6C63FF; font-family: Outfit;'>🌸 Predict Flower Species</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8c8fa3; margin-bottom: 30px;'>Enter physical measurements to classify the species, evaluate prediction reliability, and find similar training samples.</p>", unsafe_allow_html=True)
    
    # Initialize Predictor and Similarity Finder
    try:
        predictor = load_predictor_artifacts()
        similarity_finder = load_similarity_artifacts()
    except Exception as e:
        st.warning(
            f"⚠️ **Artifacts Loading Failed:** The trained models or encoders could not be loaded ({e}). "
            "Please ensure you have completed the model training phase before testing predictions."
        )
        return
        
    # Pre-populate session state values if not set
    if "sepal_length" not in st.session_state:
        st.session_state.sepal_length = 5.1
    if "sepal_width" not in st.session_state:
        st.session_state.sepal_width = 3.5
    if "petal_length" not in st.session_state:
        st.session_state.petal_length = 1.4
    if "petal_width" not in st.session_state:
        st.session_state.petal_width = 0.2
        
    # Section: Input Controls
    col_input, col_preset = st.columns([3, 1])
    
    with col_preset:
        st.markdown("<div class='glass-card'><h4>💡 Quick Select Samples</h4>", unsafe_allow_html=True)
        st.button("🌸 Use Setosa Example", on_click=load_setosa_sample, use_container_width=True)
        st.button("☘️ Use Versicolor Example", on_click=load_versicolor_sample, use_container_width=True)
        st.button("🍁 Use Virginica Example", on_click=load_virginica_sample, use_container_width=True)
        st.markdown("<span style='font-size:0.75rem; color:#575766;'>Clicking these updates the sliders instantly.</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_input:
        st.markdown("<div class='glass-card'><h4>📏 Dimension Measurements (cm)</h4>", unsafe_allow_html=True)
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            sepal_length = st.number_input(
                "Sepal Length (cm)",
                min_value=0.1,
                max_value=20.0,
                value=st.session_state.sepal_length,
                step=0.1,
                key="sepal_length"
            )
            sepal_width = st.number_input(
                "Sepal Width (cm)",
                min_value=0.1,
                max_value=20.0,
                value=st.session_state.sepal_width,
                step=0.1,
                key="sepal_width"
            )
        with col_m2:
            petal_length = st.number_input(
                "Petal Length (cm)",
                min_value=0.1,
                max_value=20.0,
                value=st.session_state.petal_length,
                step=0.1,
                key="petal_length"
            )
            petal_width = st.number_input(
                "Petal Width (cm)",
                min_value=0.1,
                max_value=20.0,
                value=st.session_state.petal_width,
                step=0.1,
                key="petal_width"
            )
        st.markdown("</div>", unsafe_allow_html=True)
        
    st.write("")
    
    # Predict button
    if st.button("🔍 Predict Flower Species", type="primary", use_container_width=True):
        st.write("")
        
        # Execute predictions (no caching of predictions)
        try:
            results = predictor.predict(sepal_length, sepal_width, petal_length, petal_width)
            sim_df, sim_explanation, sim_note = similarity_finder.find_similar(sepal_length, sepal_width, petal_length, petal_width)
        except Exception as e:
            st.error(f"❌ Prediction failed: {e}")
            return
            
        # Display Results
        col_res, col_extra = st.columns([1, 1])
        
        with col_res:
            # 1. Best Model Prediction
            predicted_sp = results["official_prediction"]
            prob_float = results["official_probability"]
            best_model_name = results["best_model_name"]
            
            st.markdown(
                f"<div class='glass-card' style='border-left: 5px solid #6C63FF;'>"
                f"<h4>🌸 Predicted Species Label</h4>"
                f"<p style='font-size: 2.2rem; font-weight: 700; color: #6C63FF; margin: 5px 0;'>{predicted_sp}</p>"
                f"<span style='font-size: 0.9rem; color: #8c8fa3;'>Calculated by: {best_model_name} (Official Best Model)</span>"
                f"</div>",
                unsafe_allow_html=True
            )
            
            # 2. Reliability indicator Card
            reliability = results["reliability_level"]
            badge_class = "badge-high" if reliability == "High" else ("badge-medium" if reliability == "Medium" else "badge-low")
            
            st.markdown(
                f"<div class='glass-card'>"
                f"<h4>🛡️ Prediction Reliability Indicator</h4>"
                f"<div style='margin-bottom: 12px;'><span class='status-badge {badge_class}'>{reliability} Reliability</span></div>",
                unsafe_allow_html=True
            )
            # Display checklist
            for check in results["reliability_checks"]:
                st.markdown(f"<span style='font-size: 0.9rem; display: block;'>{check}</span>", unsafe_allow_html=True)
                
            st.markdown(
                f"<hr style='margin: 12px 0; border: 0; border-top: 1px solid rgba(255, 255, 255, 0.05);'>"
                f"<span style='font-size: 0.78rem; color: #575766; font-style: italic;'>{results['disclaimer']}</span>"
                f"</div>",
                unsafe_allow_html=True
            )
            
            # Out-of-Range warnings if any
            if results["out_of_range"]:
                st.markdown("<div style='background-color: rgba(241, 196, 15, 0.08); border: 1px solid rgba(241, 196, 15, 0.2); border-radius: 8px; padding: 12px; margin-bottom: 20px;'>", unsafe_allow_html=True)
                st.markdown("⚠️ **Out-of-Distribution Measurements Warning:**")
                for feat, val, feat_min, feat_max in results["out_of_range"]:
                    st.markdown(f"- The input `{feat}` is **{val} cm**, which lies outside the normal training distribution limit (**{feat_min} to {feat_max} cm**). Model outputs may be unreliable.")
                st.markdown("</div>", unsafe_allow_html=True)
                
        with col_extra:
            # 3. Model Probabilities Chart
            st.markdown("<div class='glass-card'><h4>📊 Model Prediction Probabilities</h4>", unsafe_allow_html=True)
            # Get predictions table to show the bar chart
            pred_tab = results["predictions_table"]
            # Convert to DataFrame
            plot_df = pd.DataFrame({
                "Model": pred_tab["Model"],
                "Probability": pred_tab["Model probability"] # list of floats
            })
            
            fig_prob = px.bar(
                plot_df,
                y="Model",
                x="Probability",
                orientation="h",
                text="Probability",
                color="Model",
                color_discrete_sequence=["#6C63FF", "#3B5998", "#4e4e5e"],
                template="plotly_dark"
            )
            fig_prob.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                height=180,
                xaxis=dict(tickformat=".0%", range=[0.0, 1.0]),
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            fig_prob.update_traces(texttemplate="%{x:.2%}", textposition="outside")
            st.plotly_chart(fig_prob, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # 4. Three-Model Agreement Table
            st.markdown("<div class='glass-card'><h4>🤖 Multi-Model Agreement Details</h4>", unsafe_allow_html=True)
            st.markdown(f"<b>Models matching the official prediction:</b> {results['agreement_score']}")
            
            agreement_table_df = pd.DataFrame({
                "Classifier Model": pred_tab["Model"],
                "Predicted Class": pred_tab["Prediction"],
                "Model Probability": [f"{p:.2%}" for p in pred_tab["Model probability"]]
            })
            st.dataframe(agreement_table_df, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Section: Similarity Analysis (Similar flower Finder)
        st.write("")
        st.markdown("### 🔍 Similarity Explainability Analysis")
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown(f"##### 🌿 Nearest Flower Matches in Training Set")
        st.markdown(f"<span style='color: #8c8fa3;'>{sim_explanation}</span>", unsafe_allow_html=True)
        
        # Format distance column for display (standard floats mapped for display rounding)
        display_sim_df = sim_df.copy()
        display_sim_df["Distance"] = display_sim_df["Distance"].round(3)
        st.dataframe(display_sim_df, use_container_width=True, hide_index=True)
        
        st.markdown(
            f"<hr style='margin: 12px 0; border: 0; border-top: 1px solid rgba(255, 255, 255, 0.05);'>"
            f"<span style='font-size: 0.78rem; color: #575766; font-style: italic;'>💡 {sim_note}</span>"
            f"</div>",
            unsafe_allow_html=True
        )
        
    # Footer
    st.markdown(
        "<div class='footer-text'>"
        "Iris Intelligence System • Predict Flower Species"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
