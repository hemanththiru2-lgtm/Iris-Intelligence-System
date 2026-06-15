import streamlit as st

def apply_theme():
    """Applies a consistent, premium dark-mode aesthetic with custom CSS."""
    custom_css = """
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
    
    <style>
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main Page Header Gradient */
    .main-title {
        background: linear-gradient(135deg, #6C63FF 0%, #3F3D56 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
    }
    
    /* Elegant Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0d0e15;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Style sidebar navigation links explicitly to make them visible and highly readable */
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] span {
        color: #d1d5db !important;
        font-weight: 500;
    }
    
    /* Card Component */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(4px);
        -webkit-backdrop-filter: blur(4px);
        transition: all 0.3s ease;
    }
    
    .glass-card:hover {
        border-color: rgba(108, 99, 255, 0.3);
        box-shadow: 0 12px 40px 0 rgba(108, 99, 255, 0.1);
        transform: translateY(-2px);
    }
    
    /* Compact Metric Card */
    .metric-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    .metric-val {
        font-family: 'Outfit', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #6C63FF;
        margin: 4px 0;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #8c8fa3;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Alert / Indicator styles */
    .status-badge {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        text-align: center;
    }
    
    .badge-high {
        background-color: rgba(46, 204, 113, 0.15);
        color: #2ecc71;
        border: 1px solid rgba(46, 204, 113, 0.3);
    }
    
    .badge-medium {
        background-color: rgba(241, 196, 15, 0.15);
        color: #f1c40f;
        border: 1px solid rgba(241, 196, 15, 0.3);
    }
    
    .badge-low {
        background-color: rgba(231, 76, 60, 0.15);
        color: #e74c3c;
        border: 1px solid rgba(231, 76, 60, 0.3);
    }
    
    /* Workflow Connector */
    .flow-step {
        display: inline-block;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 8px 16px;
        margin: 5px;
        font-size: 0.9rem;
        font-weight: 500;
    }
    
    .flow-arrow {
        color: #6C63FF;
        font-size: 1.2rem;
        vertical-align: middle;
        margin: 0 4px;
    }
    
    /* Footer */
    .footer-text {
        text-align: center;
        color: #575766;
        font-size: 0.8rem;
        margin-top: 50px;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        padding-top: 15px;
    }
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)
    
    # Render sidebar header
    st.sidebar.markdown(
        "<div style='text-align: center; padding: 10px 0;'>"
        "<h3 style='margin: 0; color: #6C63FF; font-family: Outfit;'>Iris Intelligence</h3>"
        "<span style='font-size: 0.75rem; color: #575766;'>V1.0.0 • Portfolio Project</span>"
        "</div>"
        "<hr style='margin: 10px 0; border: 0; border-top: 1px solid rgba(255, 255, 255, 0.05);'>",
        unsafe_allow_html=True
    )
