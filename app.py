import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import logging
from pathlib import Path

from src.pipeline import get_training_pipeline, get_feature_names, get_all_models
from src.data_manager import DataLoader
from src.config import (
    TRAIN_DATA_PATH, MODEL_PATH, MODEL_DIR, NUMERIC_FEATURES, 
    CATEGORICAL_FEATURES, TARGET, ID_COLUMNS, MODEL_TYPES
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Credit Score Assessment Platform",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {background-color: #f5f7fa;}
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    .stTabs [data-baseweb="tab"] {
        background-color: #ffffff;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #4CAF50;
        color: white;
    }
    h1, h2, h3 {color: #2c3e50;}
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_data():
    """Load and cache the training dataset"""
    loader = DataLoader()
    df = loader.load_data(TRAIN_DATA_PATH)
    return df


@st.cache_resource
def load_models():
    """Load all trained models"""
    models = {}
    label_encoder = None
    
    try:
        le_path = MODEL_DIR / "label_encoder.joblib"
        if le_path.exists():
            label_encoder = joblib.load(le_path)
        
        for model_type in MODEL_TYPES:
            model_path = MODEL_DIR / f"{model_type}_model.joblib"
            if model_path.exists():
                models[model_type] = joblib.load(model_path)
        
        if MODEL_PATH.exists() and 'best' not in models:
            models['best'] = joblib.load(MODEL_PATH)
            
    except Exception as e:
        logger.error(f"Error loading models: {e}")
    
    return models, label_encoder


@st.cache_data
def load_model_comparison():
    """Load model comparison results if available"""
    comparison_path = MODEL_DIR / "model_comparison.csv"
    if comparison_path.exists():
        return pd.read_csv(comparison_path)
    return None


def page_home():
    """Home dashboard page"""
    st.title("💳 Credit Score Assessment Platform")
    st.markdown("### Automated Creditworthiness Evaluation System")
    st.divider()
    
    col1, col2, col3, col4 = st.columns(4)
    
    df = load_data()
    models, le = load_models()
    
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric("Features", f"{len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)}")
    with col3:
        st.metric("Models Trained", len(models))
    with col4:
        if le:
            st.metric("Credit Classes", len(le.classes_))
    
    st.markdown("---")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("📊 Target Distribution")
        if TARGET in df.columns:
            target_counts = df[TARGET].value_counts()
            fig = px.pie(
                values=target_counts.values,
                names=target_counts.index,
                hole=0.4,
                color_discrete_map={'Good': '#2ecc71', 'Standard': '#f39c12', 'Poor': '#e74c3c'}
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
    
    with col_right:
        st.subheader("🎯 Model Performance")
        comparison_df = load_model_comparison()
        if comparison_df is not None:
            fig = px.bar(
                comparison_df.head(5),
                x='Model',
                y='Accuracy',
                color='F1',
                text='Accuracy',
                color_continuous_scale='Greens'
            )
            fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Train models in the notebook to see performance metrics")
    
    st.markdown("---")
    st.subheader("🚀 Quick Start")
    st.markdown("""
    - **Explore Data**: Navigate to the EDA tab to analyze feature distributions and correlations
    - **Model Performance**: Check model comparison metrics and ROC curves
    - **Make Predictions**: Use the prediction form for single assessments or batch uploads
    """)


def page_eda():
    """Exploratory Data Analysis page"""
    st.title("📊 Exploratory Data Analysis")
    
    df = load_data()
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Distributions", "🔗 Correlations", "📋 Data Quality", "🎯 Target Analysis"])
    
    with tab1:
        st.subheader("Feature Distributions")
        
        col1, col2 = st.columns([1, 2])
        with col1:
            feature_type = st.radio("Feature Type", ["Numeric", "Categorical"])
            
            if feature_type == "Numeric":
                available_features = [f for f in NUMERIC_FEATURES if f in df.columns]
                selected_feature = st.selectbox("Select Feature", available_features)
            else:
                available_features = [f for f in CATEGORICAL_FEATURES if f in df.columns]
                selected_feature = st.selectbox("Select Feature", available_features)
        
        with col2:
            if feature_type == "Numeric":
                data = pd.to_numeric(df[selected_feature], errors='coerce').dropna()
                
                fig = make_subplots(rows=1, cols=2, subplot_titles=("Histogram", "Box Plot"))
                fig.add_trace(go.Histogram(x=data, nbinsx=50, name="Distribution"), row=1, col=1)
                fig.add_trace(go.Box(y=data, name="Box Plot"), row=1, col=2)
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown(f"**Statistics for {selected_feature}:**")
                col_a, col_b, col_c, col_d = st.columns(4)
                col_a.metric("Mean", f"{data.mean():.2f}")
                col_b.metric("Median", f"{data.median():.2f}")
                col_c.metric("Std Dev", f"{data.std():.2f}")
                col_d.metric("Range", f"{data.max()-data.min():.2f}")
            else:
                counts = df[selected_feature].value_counts().head(15)
                fig = px.bar(x=counts.index, y=counts.values,
                            labels={'x': selected_feature, 'y': 'Count'})
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Feature Correlations")
        
        numeric_cols = [col for col in NUMERIC_FEATURES if col in df.columns]
        numeric_df = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
        
        corr_matrix = numeric_df.corr()
        
        fig = px.imshow(
            corr_matrix,
            color_continuous_scale='RdBu_r',
            aspect='auto',
            zmin=-1, zmax=1
        )
        fig.update_layout(height=700)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("**Strongest Correlations:**")
        strong_corr = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > 0.5:
                    strong_corr.append({
                        'Feature 1': corr_matrix.columns[i],
                        'Feature 2': corr_matrix.columns[j],
                        'Correlation': corr_matrix.iloc[i, j]
                    })
        
        if strong_corr:
            st.dataframe(pd.DataFrame(strong_corr).sort_values('Correlation', ascending=False, key=abs))
        else:
            st.info("No strong correlations (|r| > 0.5) found")
    
    with tab3:
        st.subheader("Data Quality Report")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Missing Values:**")
            missing = df.isnull().sum()
            missing_pct = (missing / len(df) * 100).round(2)
            missing_df = pd.DataFrame({
                'Column': missing.index,
                'Missing': missing.values,
                'Percentage': missing_pct.values
            })
            missing_df = missing_df[missing_df['Missing'] > 0].sort_values('Missing', ascending=False)
            
            if len(missing_df) > 0:
                st.dataframe(missing_df, use_container_width=True)
            else:
                st.success("No missing values!")
        
        with col2:
            st.markdown("**Data Types:**")
            dtype_counts = df.dtypes.value_counts()
            fig = px.pie(values=dtype_counts.values, names=dtype_counts.index.astype(str))
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.subheader("Target Variable Analysis")
        
        if TARGET in df.columns:
            target_dist = df[TARGET].value_counts()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.bar(x=target_dist.index, y=target_dist.values,
                            color=target_dist.index,
                            color_discrete_map={'Good': '#2ecc71', 'Standard': '#f39c12', 'Poor': '#e74c3c'},
                            labels={'x': 'Credit Score', 'y': 'Count'})
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                for score in target_dist.index:
                    pct = (target_dist[score] / len(df) * 100)
                    st.metric(f"{score} Credit Score", f"{target_dist[score]:,}", f"{pct:.1f}%")
            
            st.markdown("**Feature Relationships with Target:**")
            selected_num_feature = st.selectbox(
                "Select numeric feature",
                [f for f in NUMERIC_FEATURES if f in df.columns]
            )
            
            plot_df = df[[selected_num_feature, TARGET]].copy()
            plot_df[selected_num_feature] = pd.to_numeric(plot_df[selected_num_feature], errors='coerce')
            plot_df = plot_df.dropna()
            
            fig = px.box(plot_df, x=TARGET, y=selected_num_feature,
                        color=TARGET,
                        color_discrete_map={'Good': '#2ecc71', 'Standard': '#f39c12', 'Poor': '#e74c3c'})
            st.plotly_chart(fig, use_container_width=True)


def page_model_performance():
    """Model performance comparison page"""
    st.title("🎯 Model Performance Analysis")
    
    comparison_df = load_model_comparison()
    models, le = load_models()
    
    if comparison_df is None:
        st.warning("No model comparison results found. Please train models in the notebook first.")
        return
    
    tab1, tab2, tab3 = st.tabs(["📊 Metrics Overview", "📈 ROC Curves", "🎨 Feature Importance"])
    
    with tab1:
        st.subheader("Model Comparison")
        # Only highlight columns that exist in the dataframe
        highlight_cols = ['Accuracy', 'F1']
        if 'ROC-AUC' in comparison_df.columns:
            highlight_cols.append('ROC-AUC')
        st.dataframe(comparison_df.style.highlight_max(axis=0, subset=highlight_cols),
                    use_container_width=True)
        
        st.markdown("---")
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
        available_metrics = [m for m in metrics if m in comparison_df.columns]
        
        if available_metrics:
            plot_df = comparison_df[['Model'] + available_metrics].melt(
                id_vars='Model', var_name='Metric', value_name='Score'
            )
            
            fig = px.bar(plot_df, x='Model', y='Score', color='Metric',
                        barmode='group', title='Performance Metrics Comparison',
                        height=500)
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No performance metrics available for visualization")
        
        col1, col2 = st.columns(2)
        with col1:
            if 'Train_Time' in comparison_df.columns and 'Accuracy' in comparison_df.columns:
                size_col = 'F1' if 'F1' in comparison_df.columns else None
                fig = px.scatter(comparison_df, x='Train_Time', y='Accuracy',
                                size=size_col, text='Model',
                                title='Accuracy vs Training Time',
                                labels={'Train_Time': 'Training Time (s)'})
                fig.update_traces(textposition='top center')
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if 'CV_Mean' in comparison_df.columns:
                fig = go.Figure()
                for _, row in comparison_df.iterrows():
                    fig.add_trace(go.Bar(
                        name=row['Model'],
                        x=['CV Score'],
                        y=[row['CV_Mean']],
                        error_y=dict(type='data', array=[row.get('CV_Std', 0)])
                    ))
                fig.update_layout(title='Cross-Validation Scores', height=400)
                st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("ROC Curves")
        st.info("ROC curves show model discrimination ability. Higher AUC = better model.")
        
        if 'ROC-AUC' in comparison_df.columns:
            st.markdown("**ROC-AUC Scores by Model:**")
            roc_df = comparison_df[['Model', 'ROC-AUC']].dropna()
            fig = px.bar(roc_df, x='Model', y='ROC-AUC',
                        color='ROC-AUC', color_continuous_scale='Greens',
                        text='ROC-AUC')
            fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Feature Importance")
        
        tree_models = [m for m in models.keys() if m in ['random_forest', 'xgboost', 'lightgbm', 'catboost']]
        
        if tree_models:
            selected_model = st.selectbox("Select Model", tree_models)
            
            pipeline = models[selected_model]
            
            try:
                if 'feature_engineering' in pipeline.named_steps:
                    classifier = pipeline.named_steps['classifier']
                else:
                    classifier = pipeline.named_steps['classifier']
                
                if hasattr(classifier, 'feature_importances_'):
                    feature_names = get_feature_names(pipeline)
                    importances = classifier.feature_importances_
                    
                    fi_df = pd.DataFrame({
                        'Feature': feature_names,
                        'Importance': importances
                    }).sort_values('Importance', ascending=False).head(20)
                    
                    fig = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
                                title=f'Top 20 Important Features - {selected_model.upper()}',
                                color='Importance', color_continuous_scale='Viridis')
                    fig.update_layout(height=600)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning(f"{selected_model} does not support feature importance")
            except Exception as e:
                st.error(f"Error extracting feature importance: {e}")
        else:
            st.info("No tree-based models available for feature importance analysis")


def page_predictions():
    """Prediction page"""
    st.title("🔮 Credit Score Predictions")
    
    models, le = load_models()
    
    if not models or not le:
        st.error("Models not loaded. Please train models in the notebook first.")
        return
    
    model_choice = st.selectbox(
        "Select Model",
        list(models.keys()),
        index=0 if 'best' not in models else list(models.keys()).index('best')
    )
    
    pipeline = models[model_choice]
    
    tab1, tab2 = st.tabs(["📝 Single Prediction", "📁 Batch Upload"])
    
    with tab1:
        st.subheader("Enter Applicant Information")
        
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            
            input_data = {}
            
            with col1:
                st.markdown("**Personal Info**")
                input_data['Age'] = st.number_input("Age", 18, 100, 30)
                input_data['Occupation'] = st.selectbox("Occupation",
                    ["Scientist", "Teacher", "Engineer", "Entrepreneur", "Developer", 
                     "Lawyer", "Doctor", "Manager", "Accountant", "Other"])
                input_data['Month'] = st.selectbox("Month",
                    ["January", "February", "March", "April", "May", "June",
                     "July", "August", "September", "October", "November", "December"])
            
            with col2:
                st.markdown("**Financial Info**")
                input_data['Annual_Income'] = st.number_input("Annual Income ($)", 0.0, 500000.0, 50000.0, 1000.0)
                input_data['Monthly_Inhand_Salary'] = st.number_input("Monthly Salary ($)", 0.0, 50000.0, 4000.0, 100.0)
                input_data['Num_Bank_Accounts'] = st.number_input("Bank Accounts", 0, 20, 2)
                input_data['Num_Credit_Card'] = st.number_input("Credit Cards", 0, 20, 3)
                input_data['Outstanding_Debt'] = st.number_input("Outstanding Debt ($)", 0.0, 100000.0, 5000.0, 500.0)
            
            with col3:
                st.markdown("**Credit Behavior**")
                input_data['Interest_Rate'] = st.number_input("Interest Rate (%)", 0.0, 50.0, 12.0, 0.5)
                input_data['Credit_Utilization_Ratio'] = st.number_input("Credit Utilization (%)", 0.0, 100.0, 30.0, 1.0)
                input_data['Num_of_Loan'] = st.number_input("Number of Loans", 0, 20, 2)
                input_data['Delay_from_due_date'] = st.number_input("Avg Delay (days)", 0, 90, 10)
                input_data['Num_of_Delayed_Payment'] = st.number_input("Delayed Payments", 0, 50, 5)
            
            col4, col5 = st.columns(2)
            
            with col4:
                input_data['Changed_Credit_Limit'] = st.number_input("Credit Limit Change ($)", -10000.0, 10000.0, 500.0, 100.0)
                input_data['Num_Credit_Inquiries'] = st.number_input("Credit Inquiries", 0, 20, 3)
                input_data['Total_EMI_per_month'] = st.number_input("Total EMI/month ($)", 0.0, 10000.0, 500.0, 50.0)
            
            with col5:
                input_data['Amount_invested_monthly'] = st.number_input("Monthly Investment ($)", 0.0, 10000.0, 200.0, 50.0)
                input_data['Monthly_Balance'] = st.number_input("Monthly Balance ($)", -10000.0, 50000.0, 1000.0, 100.0)
                input_data['Credit_Mix'] = st.selectbox("Credit Mix", ["Good", "Standard", "Bad"])
            
            input_data['Payment_of_Min_Amount'] = st.selectbox("Min Payment", ["Yes", "No", "NM"])
            input_data['Payment_Behaviour'] = st.selectbox("Payment Behavior",
                ["High_spent_Small_value_payments", "High_spent_Medium_value_payments",
                 "High_spent_Large_value_payments", "Low_spent_Small_value_payments",
                 "Low_spent_Medium_value_payments", "Low_spent_Large_value_payments"])
            
            credit_years = st.number_input("Credit History (Years)", 0, 50, 5)
            credit_months = st.number_input("Credit History (Months)", 0, 11, 6)
            input_data['Credit_History_Age'] = f"{credit_years} Years and {credit_months} Months"
            
            input_data['Type_of_Loan'] = st.text_input("Loans (comma-separated)", "Auto Loan, Personal Loan")
            
            submitted = st.form_submit_button("🔍 Assess Credit Score", use_container_width=True)
        
        if submitted:
            try:
                input_df = pd.DataFrame([input_data])
                
                loader = DataLoader()
                processed = loader.preprocess_data(input_df, [], NUMERIC_FEATURES, CATEGORICAL_FEATURES)
                
                prediction_encoded = pipeline.predict(processed)[0]
                prediction_proba = pipeline.predict_proba(processed)[0]
                
                prediction = le.inverse_transform([prediction_encoded])[0]
                
                st.markdown("---")
                st.subheader("Assessment Result:")
                
                if prediction == "Good":
                    st.success(f"### ✅ {prediction} Credit Score")
                elif prediction == "Poor":
                    st.error(f"### ❌ {prediction} Credit Score")
                else:
                    st.warning(f"### ⚠️ {prediction} Credit Score")
                
                st.markdown("**Confidence Levels:**")
                conf_df = pd.DataFrame({
                    'Category': le.classes_,
                    'Probability': prediction_proba
                }).sort_values('Probability', ascending=False)
                
                fig = px.bar(conf_df, x='Category', y='Probability',
                            color='Probability', color_continuous_scale='RdYlGn',
                            text='Probability')
                fig.update_traces(texttemplate='%{text:.1%}', textposition='outside')
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Prediction failed: {str(e)}")
    
    with tab2:
        st.subheader("Batch Processing")
        st.markdown("Upload a CSV file with applicant data for bulk assessment")
        
        uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])
        
        if uploaded_file:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.write(f"Loaded {len(batch_df)} records")
                st.dataframe(batch_df.head(), use_container_width=True)
                
                if st.button("Process Batch", use_container_width=True):
                    with st.spinner("Processing..."):
                        loader = DataLoader()
                        processed_batch = loader.preprocess_data(
                            batch_df, ID_COLUMNS, NUMERIC_FEATURES, CATEGORICAL_FEATURES
                        )
                        
                        predictions_encoded = pipeline.predict(processed_batch)
                        predictions = le.inverse_transform(predictions_encoded)
                        
                        batch_df['Predicted_Credit_Score'] = predictions
                        
                        st.success("Processing complete!")
                        
                        col1, col2, col3 = st.columns(3)
                        pred_counts = pd.Series(predictions).value_counts()
                        for score in ['Good', 'Standard', 'Poor']:
                            count = pred_counts.get(score, 0)
                            if score == 'Good':
                                col1.metric(f"🟢 {score}", count)
                            elif score == 'Standard':
                                col2.metric(f"🟡 {score}", count)
                            else:
                                col3.metric(f"🔴 {score}", count)
                        
                        st.dataframe(batch_df, use_container_width=True)
                        
                        csv = batch_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            "📥 Download Results",
                            csv,
                            "credit_predictions.csv",
                            "text/csv",
                            use_container_width=True
                        )
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")


def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["🏠 Home", "📊 Explore Data", "🎯 Model Performance", "🔮 Predictions"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "Credit Score Classification System for automated creditworthiness assessment. "
        "Developed by AbdulRahman Sami for Spinnaker Analytics."
    )
    
    if page == "🏠 Home":
        page_home()
    elif page == "📊 Explore Data":
        page_eda()
    elif page == "🎯 Model Performance":
        page_model_performance()
    elif page == "🔮 Predictions":
        page_predictions()


if __name__ == "__main__":
    main()
