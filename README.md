# Credit Score Classification Capstone

**Author:** AbdulRahman Sami  
**Organization:** Spinnaker Analytics  
**Domain:** Data Science & Artificial Intelligence  
**Deadline:** 25th November, 2025

## 1. Executive Summary
This project involves the development of a robust machine learning model to automate the assessment of creditworthiness. By leveraging financial and personal attributes, the model predicts the `Credit_Score` (Good, Standard, Poor), enabling more efficient and data-driven decision-making in credit-related processes.

## 2. Project Objectives
- **Efficiency:** Automate credit score classification to reduce manual effort.
- **Consistency:** Ensure uniform application of credit assessment criteria.
- **Risk Management:** Improve accuracy in credit risk assessment to reduce default rates.
- **Customer Experience:** Enable faster credit decisions.

## 3. Directory Structure
```plaintext
/CreditScore_Capstone
├── /data                    # Training and testing datasets
├── /notebooks               # Jupyter notebooks for EDA and Modeling
├── /src                     # Source code for the project
│   ├── __init__.py
│   ├── config.py            # Configuration and path definitions
│   ├── data_manager.py      # Data loading and schema validation
│   ├── preprocessing.py     # Custom transformers (OutlierClipper, GarbageCleaner)
│   └── pipeline.py          # Model training pipeline (XGBoost/RandomForest)
├── /tests                   # Unit tests for robustness
├── /reports                 # Documentation and reports
├── app.py                   # Streamlit Dashboard for interactive assessment
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

## 4. Technical Approach
- **Data Exploration:** Comprehensive EDA using Matplotlib, Seaborn, and Plotly.
- **Preprocessing:** 
    - **Garbage Cleaning:** Regex-based cleaning of categorical features.
    - **Imputation:** Median for numeric, Mode for categorical.
    - **Outlier Handling:** Clipping at 1st and 99th percentiles.
    - **Scaling:** StandardScaler.
- **Modeling:** Comparative analysis between **Random Forest** and **XGBoost**.
- **Evaluation:** Classification Report, Confusion Matrix, and Feature Importance.

## 5. Setup Instructions

### Prerequisites
- Python 3.8+
- Virtual Environment (recommended)

### Installation
1. Clone the repository or extract the project files.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
3. Activate the virtual environment:
   - Windows: `.\venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 6. Usage

### Running the Dashboard
Launch the interactive Streamlit dashboard to assess credit risk:
```bash
streamlit run app.py
```

### Running Tests
Verify the robustness of the pipeline:
```bash
pytest
```

### Running the Notebook
Open `notebooks/analysis_and_modeling.ipynb` in Jupyter Lab or VS Code to view the full analysis and model training process.

## 7. Deliverables
- **Source Code:** Modular Python code in `src/`.
- **Notebook:** Detailed analysis and model comparison.
- **Dashboard:** Interactive UI for predictions.
- **Report:** Feature importance and performance metrics.

---
*Submitted to Spinnaker Analytics for evaluation.*
