import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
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
        page_title="Data Analysis - Iris Intelligence",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    apply_theme()
    
    st.markdown("<h2 style='color: #6C63FF; font-family: Outfit;'>📊 Exploratory Data Analysis</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8c8fa3; margin-bottom: 30px;'>Interactively visualize feature distributions, scatter relationships, boxplots, and cross-correlations.</p>", unsafe_allow_html=True)
    
    project_root = Path(__file__).resolve().parents[1]
    cleaned_csv = project_root / "data" / "processed" / "cleaned_iris.csv"
    
    df = load_cleaned_data(cleaned_csv)
    
    if df is None:
        st.warning("⚠️ **Dataset Missing:** Cleaned dataset was not found. Please run the pipeline scripts first!")
        return
        
    features_friendly = {
        "sepal_length": "Sepal Length (cm)",
        "sepal_width": "Sepal Width (cm)",
        "petal_length": "Petal Length (cm)",
        "petal_width": "Petal Width (cm)"
    }
    
    # Left Column: Selectors and Charts
    col_left, col_right = st.columns([3, 2])
    
    with col_left:
        # 1. Scatter Plot (Dynamic Axes)
        st.markdown("<div class='glass-card'><h4>🎯 Multi-Dimensional Scatter Plot</h4>", unsafe_allow_html=True)
        col_x, col_y = st.columns(2)
        with col_x:
            x_axis = st.selectbox("Select X-Axis Feature", options=list(features_friendly.keys()), index=2, format_func=lambda x: features_friendly[x])
        with col_y:
            y_axis = st.selectbox("Select Y-Axis Feature", options=list(features_friendly.keys()), index=3, format_func=lambda x: features_friendly[x])
            
        fig_scatter = px.scatter(
            df,
            x=x_axis,
            y=y_axis,
            color="species",
            labels={
                x_axis: features_friendly[x_axis],
                y_axis: features_friendly[y_axis],
                "species": "Species"
            },
            color_discrete_map={"Iris-setosa": "#FF5A5F", "Iris-versicolor": "#3B5998", "Iris-virginica": "#00A699"},
            template="plotly_dark",
            hover_name="species"
        )
        fig_scatter.update_layout(
            margin=dict(l=20, r=20, t=10, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 2. Box Plot (Feature Selector)
        st.markdown("<div class='glass-card'><h4>📦 Species Dimensions Comparison (Boxplot)</h4>", unsafe_allow_html=True)
        box_feature = st.selectbox(
            "Select Feature for Boxplot Comparison",
            options=list(features_friendly.keys()),
            index=0,
            format_func=lambda x: features_friendly[x]
        )
        
        fig_box = px.box(
            df,
            x="species",
            y=box_feature,
            color="species",
            labels={
                box_feature: features_friendly[box_feature],
                "species": "Species"
            },
            color_discrete_map={"Iris-setosa": "#FF5A5F", "Iris-versicolor": "#3B5998", "Iris-virginica": "#00A699"},
            template="plotly_dark"
        )
        fig_box.update_layout(
            margin=dict(l=20, r=20, t=10, b=20),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_box, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_right:
        # 3. Interactive Histogram
        st.markdown("<div class='glass-card'><h4>📊 Distribution Histogram</h4>", unsafe_allow_html=True)
        hist_feature = st.selectbox(
            "Select Feature for Distribution",
            options=list(features_friendly.keys()),
            index=2,
            format_func=lambda x: features_friendly[x]
        )
        
        fig_hist = px.histogram(
            df,
            x=hist_feature,
            color="species",
            marginal="box", # Adds boxplot on top
            barmode="overlay",
            labels={
                hist_feature: features_friendly[hist_feature],
                "species": "Species"
            },
            color_discrete_map={"Iris-setosa": "#FF5A5F", "Iris-versicolor": "#3B5998", "Iris-virginica": "#00A699"},
            template="plotly_dark"
        )
        fig_hist.update_layout(
            margin=dict(l=20, r=20, t=10, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 4. Correlation Heatmap (px.imshow)
        st.markdown("<div class='glass-card'><h4>🌡️ Feature Correlation Matrix</h4>", unsafe_allow_html=True)
        corr_df = df[list(features_friendly.keys())].corr()
        fig_heat = px.imshow(
            corr_df,
            x=[features_friendly[c] for c in corr_df.columns],
            y=[features_friendly[c] for c in corr_df.index],
            color_continuous_scale="RdBu_r",
            aspect="auto",
            text_auto=".2f",
            zmin=-1.0,
            zmax=1.0,
            template="plotly_dark"
        )
        fig_heat.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            height=280,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_heat, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    # Section: Key Findings
    st.markdown("### 💡 Key Analytical Insights")
    st.markdown(
        "<div class='glass-card'>"
        "<ul>"
        "<li><b>Petal measurements separate the species better than sepal measurements:</b> If you look at the scatter plot using Petal Length vs Petal Width, "
        "the boundaries are extremely clear. Iris Setosa is completely isolated from the other two species.</li>"
        "<li><b>Iris Setosa has the smallest petals:</b> Petals are consistently around 1.0 to 1.9 cm long and 0.1 to 0.6 cm wide.</li>"
        "<li><b>Iris Virginica generally has the largest petals:</b> Petals are consistently around 4.5 to 6.9 cm long and 1.4 to 2.5 cm wide.</li>"
        "<li><b>Iris Versicolor lies in the middle:</b> It acts as the transition class, with some slight overlap in features at the boundaries of Iris Virginica.</li>"
        "</ul>"
        "</div>",
        unsafe_allow_html=True
    )
    
    # Footer
    st.markdown(
        "<div class='footer-text'>"
        "Iris Intelligence System • Data Analysis"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
