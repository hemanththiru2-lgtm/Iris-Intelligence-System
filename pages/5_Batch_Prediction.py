import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
import sys

# Resolve paths to import src modules
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.batch_predict import BatchPredictor
from src.theme import apply_theme

@st.cache_resource
def load_batch_predictor():
    """Loads and caches the BatchPredictor resource."""
    return BatchPredictor()

def main():
    st.set_page_config(
        page_title="Batch CSV Prediction - Iris Intelligence",
        page_icon="📥",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    apply_theme()
    
    st.markdown("<h2 style='color: #6C63FF; font-family: Outfit;'>📥 Batch CSV Prediction</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8c8fa3; margin-bottom: 30px;'>Upload a CSV file of flower measurements (limit 10,000 rows) to run batch predictions using the selected best model.</p>", unsafe_allow_html=True)
    
    # Initialize predictor
    try:
        predictor = load_batch_predictor()
    except Exception as e:
        st.warning(
            f"⚠️ **Batch Predictor Initializing Failed:** Could not load models ({e}). "
            "Please train the models before calling batch predictions."
        )
        return
        
    # Section: Upload Widget
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("##### 📁 Upload Feature Dataset (CSV format only)")
    uploaded_file = st.file_uploader("Choose a CSV file containing sepal_length, sepal_width, petal_length, petal_width", type=["csv"])
    
    st.markdown(
        "<span style='font-size: 0.8rem; color: #8c8fa3;'>"
        "Note: Upload file columns are case-insensitive and can contain spaces (e.g. 'Sepal Length'). They are normalized automatically. "
        "Rows with negative or zero values will be marked as failed instead of crashing the system. Limit: 10,000 rows."
        "</span>"
        "</div>",
        unsafe_allow_html=True
    )
    
    st.write("")
    
    if uploaded_file is not None:
        # 1. Parse CSV and catch exceptions
        try:
            uploaded_df = pd.read_csv(uploaded_file)
        except pd.errors.EmptyDataError:
            st.error("❌ The uploaded CSV file is empty.")
            return
        except pd.errors.ParserError:
            st.error("❌ The uploaded file is not a valid CSV format.")
            return
        except Exception as e:
            st.error(f"❌ Failed to parse file: {e}")
            return
            
        st.markdown("### 📊 Batch Prediction Results")
        
        # Execute prediction
        try:
            results_df, stats = predictor.predict_dataframe(uploaded_df)
        except Exception as e:
            st.error(f"❌ Batch Validation Failure: {e}")
            return
            
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-label'>Total Rows</div>"
                f"<div class='metric-val'>{stats['total_rows']}</div>"
                f"</div>",
                unsafe_allow_html=True
            )
        with col2:
            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-label'>Successful Predictions</div>"
                f"<div class='metric-val' style='color: #2ecc71;'>{stats['valid_rows']}</div>"
                f"</div>",
                unsafe_allow_html=True
            )
        with col3:
            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-label'>Failed Rows</div>"
                f"<div class='metric-val' style='color: #e74c3c;'>{stats['invalid_rows']}</div>"
                f"</div>",
                unsafe_allow_html=True
            )
        with col4:
            success_rate = stats['valid_rows'] / stats['total_rows'] if stats['total_rows'] > 0 else 0.0
            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-label'>Success Rate</div>"
                f"<div class='metric-val'>{success_rate:.2%}</div>"
                f"</div>",
                unsafe_allow_html=True
            )
            
        st.write("")
        
        # Display Table and Distribution side by side
        col_table, col_chart = st.columns([3, 2])
        
        with col_table:
            st.markdown("<div class='glass-card'><h4>📋 Processed Predictions Logs</h4>", unsafe_allow_html=True)
            
            # Format display dataframe (do not modify underlying results_df so download file remains exact)
            display_df = results_df.copy()
            # Format successful probability values to display percentage, keep empty for failed
            display_df["model_probability"] = display_df["model_probability"].map(
                lambda x: f"{x:.2%}" if pd.notna(x) else ""
            )
            # Reorder for user readability
            readable_cols = [
                "sepal_length", "sepal_width", "petal_length", "petal_width",
                "prediction_status", "predicted_species", "model_probability",
                "validation_error", "out_of_range_warning"
            ]
            # Handle missing cols gracefully if any
            display_df = display_df[[c for c in readable_cols if c in display_df.columns]]
            
            st.dataframe(display_df, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Download button for raw results_df (original float probabilities and blank invalid fields)
            results_csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Complete Predictions CSV",
                data=results_csv,
                file_name="iris_batch_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )
            
        with col_chart:
            st.markdown("<div class='glass-card'><h4>📊 Predicted Class Distribution</h4>", unsafe_allow_html=True)
            
            # Only count success species
            success_df = results_df[results_df["prediction_status"] == "Success"]
            
            if success_df.empty:
                st.info("No successful predictions to display distribution.")
            else:
                dist = success_df["predicted_species"].value_counts().reset_index()
                dist.columns = ["Predicted Species", "Count"]
                
                fig_dist = px.pie(
                    dist,
                    names="Predicted Species",
                    values="Count",
                    color="Predicted Species",
                    color_discrete_map={"Iris-setosa": "#FF5A5F", "Iris-versicolor": "#3B5998", "Iris-virginica": "#00A699"},
                    template="plotly_dark",
                    hole=0.4
                )
                fig_dist.update_layout(
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=280,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )
                st.plotly_chart(fig_dist, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Simple instructions card
            st.markdown("<div class='glass-card'><h4>💡 Troubleshooting Batch Rejections</h4>", unsafe_allow_html=True)
            st.markdown(
                "<ul>"
                "<li><b>Missing columns:</b> Ensure your file contains the four headers <code>sepal_length</code>, <code>sepal_width</code>, <code>petal_length</code>, <code>petal_width</code>.</li>"
                "<li><b>Invalid values:</b> Check for empty cells or text entries in measurement columns.</li>"
                "<li><b>Impossible values:</b> Measurements must be numbers greater than zero. Values like 0.0 or -1.5 will be marked as 'Failed'.</li>"
                "</ul>",
                unsafe_allow_html=True
            )
            st.markdown("</div>", unsafe_allow_html=True)
            
    # Footer
    st.markdown(
        "<div class='footer-text'>"
        "Iris Intelligence System • Batch CSV Prediction"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
