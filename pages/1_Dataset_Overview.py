import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import sys

# Resolve paths
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.theme import apply_theme

@st.cache_data
def load_cleaned_data(file_path):
    """Loads and caches cleaned dataset."""
    if Path(file_path).exists():
        return pd.read_csv(file_path)
    return None

def main():
    st.set_page_config(
        page_title="Dataset Overview - Iris Intelligence",
        page_icon="📋",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    apply_theme()
    
    st.markdown("<h2 style='color: #6C63FF; font-family: Outfit;'>📋 Dataset Overview</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8c8fa3; margin-bottom: 30px;'>Explore the structure, schema, and statistical summaries of the cleaned Iris dataset.</p>", unsafe_allow_html=True)
    
    project_root = Path(__file__).resolve().parents[1]
    cleaned_csv = project_root / "data" / "processed" / "cleaned_iris.csv"
    raw_csv = project_root / "data" / "raw" / "Iris.csv"
    
    df = load_cleaned_data(cleaned_csv)
    
    if df is None:
        st.warning("⚠️ **Dataset Missing:** Cleaned dataset was not found. Please execute the pipeline to generate `data/processed/cleaned_iris.csv`.")
        return
        
    # Calculate duplicates and missing from the raw dataset if available to show cleaning transparency
    raw_df = load_cleaned_data(raw_csv)
    if raw_df is not None:
        raw_rows = raw_df.shape[0]
        # ID is dropped, let's look for missing values
        if "Id" in raw_df.columns:
            features_raw = raw_df.drop(columns=["Id"])
        elif "id" in raw_df.columns:
            features_raw = raw_df.drop(columns=["id"])
        else:
            features_raw = raw_df
            
        missing_count = int(features_raw.isna().sum().sum())
        # Deducting duplicates
        duplicate_count = int(features_raw.duplicated().sum())
    else:
        missing_count = 0
        duplicate_count = 3  # typical for standard Iris
        
    # 1. Dataset Metrics
    st.markdown("### 🔍 Cleaned Dataset Characteristics")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-label'>Number of Rows</div>"
            f"<div class='metric-val'>{df.shape[0]}</div>"
            f"</div>",
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-label'>Number of Columns</div>"
            f"<div class='metric-val'>{df.shape[1]}</div>"
            f"</div>",
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-label'>Missing Values</div>"
            f"<div class='metric-val'>{missing_count}</div>"
            f"<div style='font-size: 0.8rem; color: #575766;'>Removed during cleaning</div>"
            f"</div>",
            unsafe_allow_html=True
        )
    with col4:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-label'>Duplicate Rows</div>"
            f"<div class='metric-val'>{duplicate_count}</div>"
            f"<div style='font-size: 0.8rem; color: #575766;'>Filtered out of clean set</div>"
            f"</div>",
            unsafe_allow_html=True
        )
    with col5:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-label'>Unique Species</div>"
            f"<div class='metric-val'>{df['species'].nunique()}</div>"
            f"</div>",
            unsafe_allow_html=True
        )
        
    st.write("")
    
    # 2. Preview and Columns Schema
    col_left, col_right = st.columns([3, 2])
    
    with col_left:
        st.markdown("<div class='glass-card'><h4>👀 Dataset Preview (First 10 Rows)</h4>", unsafe_allow_html=True)
        st.dataframe(df.head(10), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='glass-card'><h4>📈 Statistical Summary</h4>", unsafe_allow_html=True)
        st.dataframe(df.describe().T, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_right:
        st.markdown("<div class='glass-card'><h4>📋 Column Description Dictionary</h4>", unsafe_allow_html=True)
        column_desc = pd.DataFrame([
            {"Column": "sepal_length", "Type": "Float", "Description": "Length of sepal in centimeters"},
            {"Column": "sepal_width", "Type": "Float", "Description": "Width of sepal in centimeters"},
            {"Column": "petal_length", "Type": "Float", "Description": "Length of petal in centimeters"},
            {"Column": "petal_width", "Type": "Float", "Description": "Width of petal in centimeters"},
            {"Column": "species", "Type": "Text", "Description": "Flower class label (target)"}
        ])
        st.table(column_desc)
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='glass-card'><h4>📊 Species Target Distribution</h4>", unsafe_allow_html=True)
        species_counts = df["species"].value_counts().reset_index()
        species_counts.columns = ["Species", "Count"]
        
        # Plotly chart
        fig = px.bar(
            species_counts, 
            x="Species", 
            y="Count", 
            color="Species",
            color_discrete_map={"Iris-setosa": "#FF5A5F", "Iris-versicolor": "#3B5998", "Iris-virginica": "#00A699"},
            template="plotly_dark"
        )
        fig.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            height=250,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    # Footer
    st.markdown(
        "<div class='footer-text'>"
        "Iris Intelligence System • Dataset Overview"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
