# --- IMPORTS (Cleaned and Error-Free) ---
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from scipy.stats import spearmanr
from sklearn.preprocessing import LabelEncoder

# ----------------------------------------------------
# CONFIGURATION & CUSTOM STYLES (IMPRESSIVE DARK MODE)
# ----------------------------------------------------
st.set_page_config(page_title="Auto Data Analyzer", page_icon="📊", layout="wide")

# Initialize session state for the dataframe
if 'data_modified' not in st.session_state:
    st.session_state.data_modified = pd.DataFrame() 

# --- Helper Functions (No Change) ---
def categorize_correlation(corr):
    abs_corr = abs(corr)
    if abs_corr >= 0.7:
        return "Strong 💪"
    elif abs_corr >= 0.4:
        return "Moderate 👍"
    else:
        return "Weak/None 🤏"

def encode_categorical(df_in):
    df2 = df_in.copy()
    encoder = LabelEncoder()
    # Safely iterate through categorical columns
    for col in df2.select_dtypes(include="object").columns:
        unique_values = df2[col].dropna().unique()
        if len(unique_values) > 1:
            try:
                df2[col] = encoder.fit_transform(df2[col].astype(str))
            except Exception:
                pass
    return df2

# --- ADVANCED DARK MODE CSS BLOCK (Enhanced Styling) ---
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;600;700&display=swap');

        /* Base Fonts and Colors */
        html, body, [class*="css"] {
            font-family: 'Roboto', sans-serif;
            color: #f0f0f0; /* White/Light Text */
        }
        
        /* Center Content Container and Limit Width */
        div.block-container {
            max-width: 1300px; /* Slightly wider for better visualization */
            padding-left: 25px;
            padding-right: 25px;
            margin: 0 auto;
            color: #f0f0f0; 
        }
        
        /* Main App Background (Dark) */
        .stApp, [data-testid="stHeader"], [data-testid="stAppViewContainer"] {
            background-color: #0d1117; /* GitHub Dark Background (Black) */
            color: #f0f0f0; 
        }
        
        /* General Card/Content Container Styling */
        /* Targets the vertical block that holds the main content (tabs, sections) */
        [data-testid="stVerticalBlock"] > div:first-child,
        [data-testid="stVerticalBlock"] > div:nth-child(2) {
            background-color: #161b22; /* Slightly Lighter Card Background */
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 5px 20px rgba(0, 0, 0, 0.6); /* Deeper shadow */
            margin-bottom: 25px;
            border: 1px solid #21262d; /* Subtle inner border */
        }
        
        /* Custom Styling for KPI/Metrics Container */
        .kpi-container {
            background-color: #0d1117; /* Darker background for contrast */
            padding: 15px;
            border-radius: 8px;
            border: 2px solid #58a6ff; /* Vibrant blue frame */
            margin-bottom: 30px;
            box-shadow: 0 3px 10px rgba(88, 166, 255, 0.3); /* Glowing blue shadow */
        }

        /* Titles and Headers */
        h1 {
            color: #58a6ff; /* Vibrant Blue for Main Title */
            font-weight: 700;
        }
        h2, h3, h4 {
            color: #c9d1d9; /* Light Grey for Subheaders */
            border-bottom: 1px solid #21262d; 
            padding-bottom: 8px;
            margin-top: 15px;
        }
        
        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #0d1117;
        }

        /* Sidebar content text */
        [data-testid="stSidebar"] .stMarkdown,
        [data-testid="stSidebar"] label {
            color: #f0f0f0 !important; 
        }
        
        /* Inputs (General) - Dark */
        .stTextInput > div > div > input,
        .stSelectbox > div > div,
        .stMultiSelect > div > div,
        [data-testid="stExpander"] {
            background-color: #0d1117 !important;
            border: 1px solid #30363d;
            color: #c9d1d9;
            border-radius: 6px;
        }

        /* Primary Button Styling (Vibrant Teal Accent) */
        div.stButton > button {
            background-color: #03dac6; 
            color: #121212; 
            font-weight: bold;
            border: none;
            border-radius: 4px;
            transition: background-color 0.2s;
        }
        div.stButton > button:hover {
            background-color: #06c7b3;
        }

        /* Metric Styling */
        [data-testid="stMetricValue"] {
            color: #03dac6; /* Teal color for the main value */
            font-size: 1.5em; 
            font-weight: 700;
        }
        [data-testid="stMetricLabel"] {
            color: #c9d1d9; /* Light grey for the label */
        }

        /* Tabs Styling */
        [data-baseweb="tab-list"] button[aria-selected="true"] {
            color: #58a6ff !important; 
            border-bottom: 3px solid #58a6ff !important; /* Thicker accent line */
            font-weight: 600;
        }

        /* Expander Header Styling */
        .streamlit-expanderHeader {
            color: #58a6ff; 
            background-color: #161b22;
            font-weight: 600;
        }
        
        /* DataFrame Styling for the preview */
        .main [data-testid="stDataFrame"] {
            border: 1px solid #30363d; 
            border-radius: 6px;
        }
        
        /* Info/Success/Warning boxes */
        [data-testid="stAlert"] {
            border-left: 5px solid;
            border-radius: 6px;
        }

    </style>
""", unsafe_allow_html=True)
# --- END ADVANCED DARK MODE CSS BLOCK ---

# ------------------------------------
# HEADER SECTION
# ------------------------------------
col1, col2 = st.columns([1, 6])
with col1:
    st.markdown("<div style='font-size: 3em;'>🚀</div>", unsafe_allow_html=True) 
with col2:
    st.title("Auto Data Analyzer Pro")
    st.markdown("Automate **Exploratory Data Analysis (EDA)**, Visualization, and Statistical Analysis instantly in a few clicks.")

st.markdown("---")

# ------------------------------------
# SIDEBAR: UPLOAD & SETTINGS
# ------------------------------------
with st.sidebar:
    st.header("📂 Data Settings")
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    
    st.sidebar.markdown("---")
    st.header("⚙️ Data Preparation")
    clean_data = st.checkbox("Impute Missing Values (Median/Mode)", value=True, help="Fills missing numeric data with the median and categorical data with the mode.")
    
    st.sidebar.markdown("---")
    st.info("Built with Streamlit and Python for a beautiful data science experience.")

# ------------------------------------
# MAIN APP LOGIC
# ------------------------------------
df = st.session_state.data_modified

if uploaded_file:
    @st.cache_data(show_spinner="Loading and inferring data types...")
    def load_data(file):
        df_temp = pd.read_csv(file, dtype=object) 
        for col in df_temp.columns:
            df_temp[col] = pd.to_numeric(df_temp[col], errors='ignore')
        return df_temp

    df_loaded = load_data(uploaded_file)
    
    if df.empty or 'uploaded_file_name' not in st.session_state or st.session_state.uploaded_file_name != uploaded_file.name:
        st.session_state.data_modified = df_loaded.copy()
        st.session_state.uploaded_file_name = uploaded_file.name 
        df = st.session_state.data_modified
    
    df = st.session_state.data_modified
    
    if clean_data:
        numeric_cols_to_fill = df.select_dtypes(include=np.number).columns
        df[numeric_cols_to_fill] = df[numeric_cols_to_fill].fillna(df[numeric_cols_to_fill].median())
        
        for col in df.select_dtypes(include=['object', 'category', 'bool']).columns:
            if not df[col].mode().empty:
                 df[col] = df[col].fillna(df[col].mode()[0])
            
        st.sidebar.success("✅ Data Cleaned Successfully")

    # Recalculate column lists after cleaning/imputation
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    numeric_cols = [col for col in numeric_cols if df[col].nunique() < 0.9 * df.shape[0]]
    
    categorical_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    categorical_cols = [col for col in categorical_cols if df[col].nunique() < 50 and df[col].nunique() > 1]
    
    def is_numeric_for_plot(col_name):
        return pd.api.types.is_numeric_dtype(df[col_name])

    # ------------------------------------
    # TOP METRICS (KPIs) - ENHANCED CONTAINER
    # ------------------------------------
    st.subheader("💡 Dataset Key Metrics")
    st.markdown('<div class="kpi-container">', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Rows", f"{df.shape[0]:,}")
    m2.metric("Total Columns", df.shape[1])
    m3.metric("Numeric Features", len(numeric_cols))
    m4.metric("Categorical Features", len(categorical_cols))
    st.markdown('</div>', unsafe_allow_html=True) 

    # ------------------------------------
    # TABS FOR BETTER UX 
    # ------------------------------------
    tab1, tab2, tab3 = st.tabs(["📄 Data Overview", "🔬 Univariate Analysis", "🔗 Bivariate Analysis"])

    # TAB 1: DATASET OVERVIEW
    with tab1:
        st.subheader("🔍 Data Preview & Structure")
        
        if not df.head().empty:
            st.dataframe(df.head(10), use_container_width=True) 
        else:
            st.error("The DataFrame appears to be empty or failed to load properly.")

        with st.expander("📌 View Summary Statistics (`df.describe()`)"):
            st.dataframe(df.describe(include="all"), use_container_width=True)
            
        with st.expander("ℹ️ Data Types Info"):
            st.dataframe(df.dtypes.rename('Dtype').astype(str), use_container_width=True) 

    # TAB 2: UNIVARIATE ANALYSIS 
    with tab2:
        st.subheader("🔬 Single Variable Distribution & Outliers")
        st.markdown("Analyze the shape, spread, and central tendency of individual features. ")
        
        if numeric_cols:
            
            # --- ROW 1: HISTOGRAM AND KDE PLOT (Side by Side) ---
            col_hist, col_kde = st.columns(2)
            
            with col_hist:
                st.markdown("### 📊 Distribution (Histogram)")
                hist_col = st.selectbox("Select Column for Histogram", numeric_cols, key="hist_col")
                fig_hist = px.histogram(df, x=hist_col, 
                                         title=f'Histogram of **{hist_col}**',
                                         template="plotly_dark", 
                                         opacity=0.8,
                                         color_discrete_sequence=['#58a6ff']) 
                st.plotly_chart(fig_hist, use_container_width=True)
            
            with col_kde:
                st.markdown("### 📈 Density (KDE Plot)")
                kde_col = st.selectbox("Select Column for KDE Plot", numeric_cols, key="kde_col")
                
                with plt.style.context('dark_background'): 
                    # Compact Matplotlib figure size
                    fig_kde, ax_kde = plt.subplots(figsize=(6, 3.5)) 
                    ax_kde.set_title(f'Kernel Density Estimate of **{kde_col}**', color="#c9d1d9", fontsize=12)
                    sns.kdeplot(df[kde_col], ax=ax_kde, fill=True, color="#03dac6", alpha=0.7) 
                    ax_kde.tick_params(colors="#c9d1d9")
                    ax_kde.xaxis.label.set_color('#c9d1d9')
                    ax_kde.yaxis.label.set_color('#c9d1d9')
                    
                    plt.tight_layout() 
                    st.pyplot(fig_kde, use_container_width=True)
            
            st.markdown("---") # Separator
            
            # --- ROW 2: BOXPLOT (Full Width) ---
            # Boxplot usually looks better full width or at least larger to show outliers clearly
            st.markdown("### 📦 Outliers (Boxplot)")
            box_col = st.selectbox("Select Column for Boxplot", numeric_cols, key="box_single")
            fig_box = px.box(df, y=box_col, 
                             title=f'Box Plot (Outliers) of **{box_col}**',
                             template="plotly_dark", 
                             color_discrete_sequence=['#03dac6'])
            st.plotly_chart(fig_box, use_container_width=True)
            
        else:
            st.info("No sufficient numeric columns found for distribution plots.")

        st.markdown("---")
        
        # --- Categorical Plots (Side by Side) ---
        if categorical_cols:
            
            col_bar, col_pie = st.columns(2)
            
            with col_bar:
                # --- 4. Categorical Counts (Bar Plot) ---
                st.markdown("### 📊 Categorical Counts (Bar Plot)")
                bar_col = st.selectbox("Select Categorical Column for Bar Plot", categorical_cols, key="bar_col")
                
                counts = df[bar_col].value_counts().reset_index()
                counts.columns = [bar_col, 'Count']
                
                fig_bar = px.bar(counts, x=bar_col, y='Count',
                                 title=f'Count of **{bar_col}** Categories',
                                 template="plotly_dark",
                                 color_discrete_sequence=['#bb86fc']) 
                fig_bar.update_layout(xaxis={'categoryorder':'total descending'})
                st.plotly_chart(fig_bar, use_container_width=True)

            with col_pie:
                # --- 5. Categorical Share (Pie Chart) ---
                st.markdown("### 🥧 Top Category Share (Pie Chart)")
                pie_col = st.selectbox("Select Column for Pie Chart", categorical_cols, key="pie_col")
                
                # Use top 10 categories + 'Other' for cleaner visualization
                top_n = 10
                top_counts = df[pie_col].value_counts().head(top_n)
                
                if len(df[pie_col].unique()) > top_n:
                     other_count = df[pie_col].shape[0] - top_counts.sum()
                     top_counts['Other'] = other_count
                     
                pie_df = top_counts.reset_index()
                pie_df.columns = [pie_col, 'Count']
                
                fig_pie = px.pie(pie_df, values='Count', names=pie_col,
                                 title=f'Share of Top Categories in **{pie_col}**',
                                 template="plotly_dark")
                fig_pie.update_traces(marker=dict(line=dict(color='#161b22', width=1)), pull=[0.05] * top_n)
                st.plotly_chart(fig_pie, use_container_width=True)
            
        else:
            st.info("No sufficient categorical columns found for count/share plots.")


    # TAB 3: BIVARIATE ANALYSIS 
    with tab3:
        st.subheader("🔗 Two-Variable Relationship Analysis")
        st.markdown("Explore how features interact using correlation and comparison plots.")

        # Row 1: Correlation Heatmap
        st.markdown("#### 🔥 Pearson Correlation Heatmap (Numeric)")
        if len(numeric_cols) > 1:
            with plt.style.context('dark_background'): 
                # Compact Matplotlib figure size
                fig_corr, ax = plt.subplots(figsize=(8, 6)) 
                ax.set_title("Pairwise Pearson Correlation Heatmap of Numeric Features", fontsize=14, color="#f0f0f0") 
                
                sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", 
                            linewidths=0.5, ax=ax, linecolor="#161b22", cbar_kws={'label': 'Correlation Coefficient'}) 
                
                ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
                ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
                plt.tight_layout()
                st.pyplot(fig_corr)
                

        else:
            st.warning("Not enough numeric columns (min 2) for a correlation heatmap.")

        st.markdown("---")

        # Row 2: Scatter/Box Plot/Line/Violin Visualizer
        st.markdown("#### 📈 Visual Relationship Plotter")
        
        plot_type = st.radio("Select Plot Type", [
            "Scatter Plot (Numeric vs Numeric)", 
            "Line Chart (Numeric vs Numeric)",
            "Box Plot (Category vs Numeric)",
            "Violin Plot (Category vs Numeric)" 
        ], horizontal=True, key="plot_type_select")
        
        guidance = ""
        all_cols = df.columns.tolist()

        # Update guidance and options based on selection
        if "Scatter Plot" in plot_type or "Line Chart" in plot_type:
            guidance = "Select **Numeric** features for both axes. Ideal for finding trends."
            y_options = numeric_cols if numeric_cols else all_cols
            x_options = numeric_cols if numeric_cols else all_cols
        else: # Box Plot or Violin Plot
            guidance = "Select a **Categorical** feature for one axis and a **Numeric** feature for the other. Ideal for comparing distributions across groups."
            y_options = numeric_cols if numeric_cols else all_cols 
            x_options = categorical_cols if categorical_cols else all_cols 


        st.info(f"👉 **Guidance**: {guidance}")
        
        col_sel1, col_sel2 = st.columns(2)
        
        with col_sel1:
            if not y_options: y_options = all_cols 
            y_feature = st.selectbox("Y-axis (Target/Value)", y_options, key="y_axis_viz")
        with col_sel2:
            if not x_options: x_options = all_cols
            default_x_index = 0
            if y_feature in x_options and len(x_options) > 1:
                try:
                    current_index = x_options.index(y_feature)
                    default_x_index = (current_index + 1) % len(x_options)
                except ValueError:
                    pass

            x_feature = st.selectbox("X-axis (Comparison Feature)", x_options, index=default_x_index, key="x_axis_viz")
        
        # --- PLOTTING LOGIC ---
        
        if "Scatter Plot" in plot_type:
            if not is_numeric_for_plot(y_feature) or not is_numeric_for_plot(x_feature):
                st.warning("⚠️ Scatter Plot requires both X and Y axes to be **numerical** data. Please check your selections.")
            else:
                title = f'Scatter Plot: {y_feature} vs {x_feature}'
                fig_rel = px.scatter(df, x=x_feature, y=y_feature, 
                                     title=title, 
                                     template="plotly_dark", 
                                     color_discrete_sequence=['#bb86fc'])
                st.plotly_chart(fig_rel, use_container_width=True)

        elif "Line Chart" in plot_type:
            if not is_numeric_for_plot(y_feature) or not is_numeric_for_plot(x_feature):
                st.warning("⚠️ Line Chart requires both X and Y axes to be **numerical** data. Please check your selections.")
            else:
                title = f'Line Chart: {y_feature} vs {x_feature}'
                fig_rel = px.line(df.sort_values(by=x_feature), x=x_feature, y=y_feature, 
                                     title=title, 
                                     template="plotly_dark", 
                                     color_discrete_sequence=['#58a6ff'])
                st.plotly_chart(fig_rel, use_container_width=True)
            
        elif "Box Plot" in plot_type or "Violin Plot" in plot_type:
            
            is_y_num = is_numeric_for_plot(y_feature)
            is_x_num = is_numeric_for_plot(x_feature)
            
            # Determine which is Cat and which is Num
            if is_y_num and not is_x_num:
                cat_feature, num_feature = x_feature, y_feature
            elif not is_y_num and is_x_num:
                cat_feature, num_feature = y_feature, x_feature
            else:
                cat_feature, num_feature = None, None

            if cat_feature and num_feature:
                if df[cat_feature].nunique() > 50:
                    st.warning(f"⚠️ **{cat_feature}** has too many unique values ({df[cat_feature].nunique()}) for a meaningful {plot_type.split('(')[0]} comparison.")
                else:
                    title = f'{plot_type.split("(")[0]}: Distribution of {num_feature} by {cat_feature}'
                    
                    if "Box Plot" in plot_type:
                        fig_rel = px.box(df, x=cat_feature, y=num_feature, 
                                         title=title, 
                                         template="plotly_dark", 
                                         color_discrete_sequence=['#03dac6'])
                    elif "Violin Plot" in plot_type: 
                        fig_rel = px.violin(df, x=cat_feature, y=num_feature, 
                                         title=title, 
                                         template="plotly_dark",
                                         box=True, 
                                         points="outliers", 
                                         color_discrete_sequence=['#ff6f69']) 
                    
                    st.plotly_chart(fig_rel, use_container_width=True)
            else:
                st.warning("⚠️ This plot requires exactly one **categorical** variable and one **numeric** variable. Please select columns accordingly.")
        
        st.markdown("---")
        
        # Correlation Strength Table
        st.markdown("#### 🎯 Feature Relationship Analyzer: Strength Table (Spearman)")
        st.markdown("Calculates the monotonic relationship between the selected 'Y-axis (Target/Value)' and all other numeric features.")
        
        target_corr_feature = y_feature 
        
        if pd.api.types.is_numeric_dtype(df[target_corr_feature]) and len(df[target_corr_feature].dropna()) > 1:
            df_for_corr = encode_categorical(df) 
            result = []
            
            for col in df_for_corr.columns:
                if col != target_corr_feature and pd.api.types.is_numeric_dtype(df_for_corr[col]):
                    clean_data_subset = df_for_corr[[target_corr_feature, col]].dropna()
                    if len(clean_data_subset) > 1:
                        try:
                            corr, _ = spearmanr(clean_data_subset[target_corr_feature], clean_data_subset[col])
                            strength = categorize_correlation(corr)
                            result.append([col, round(corr, 4), strength])
                        except Exception:
                            pass
            
            result_df = pd.DataFrame(result, columns=["Feature", "Correlation (Spearman)", "Strength"]).sort_values(by="Correlation (Spearman)", key=abs, ascending=False).reset_index(drop=True)
            
            if not result_df.empty:
                st.dataframe(
                    result_df.style.background_gradient(
                        cmap="coolwarm", 
                        subset=["Correlation (Spearman)"],
                        vmin=-1, vmax=1
                    ).set_properties(**{'font-size': '14px'}), 
                    use_container_width=True
                )
            else:
                 st.warning(f"Could not calculate Spearman correlation for any other feature against '{target_corr_feature}'. Ensure other features have variability.")
                 
        else:
            st.warning(f"Feature '**{target_corr_feature}**' cannot be reliably analyzed with Spearman correlation as the primary target. Please select a numerical feature with more than one unique value.")


# EMPTY STATE
else:
    st.info("👋 Welcome! Upload a CSV file in the sidebar to begin your automated data analysis journey.")
    st.markdown("---")
    st.markdown("## ✨ Key Features")
    st.markdown("""
    * **Automated EDA**: Get instant data previews and summary statistics.
    * **Intelligent Cleaning**: One-click missing value imputation (Median/Mode).
    * **Visual Analysis**: Generate Histograms, Box Plots, Density plots, and Pie Charts.
    * **Relationship Mapping**: View Correlation Heatmaps, Scatter Plots, Line Charts, Box Plots, and Violin Plots.
    * **Robust Metrics**: Spearman correlation strength analysis.
    """)
    st.markdown("Ready to transform your data exploration? **Upload a file now!**")