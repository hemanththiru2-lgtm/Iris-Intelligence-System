# Iris Intelligence System: Classification, Reliability and Similarity Analysis

The **Iris Intelligence System** is a production-grade machine learning classification web application built on the classic Iris dataset. Beyond simple class predictions, it implements:
1. **Multi-Model Agreement Analysis:** Compares predictions from Logistic Regression (with custom scaling pipeline), Decision Tree, and Random Forest.
2. **Rule-Based Prediction Reliability:** Dynamically evaluates prediction confidence using strict criteria based on probability thresholds, features boundaries, and models agreement.
3. **Similarity Explainability:** Finds the 5 closest records in the training set using Euclidean distance in standardized feature space.
4. **Transparent Batch Classification:** Processes up to 10,000 rows in CSV, outputting status warnings, and preserving invalid rows with detailed rejection messages.

---

## 📂 Project Structure

```text
iris-flower-classification/
│
├── data/
│   ├── raw/
│   │   └── Iris.csv              # Raw copy of the Iris dataset
│   │
│   └── processed/
│       ├── cleaned_iris.csv      # Deduplicated and validated clean dataset
│       ├── X_train.csv           # Training features
│       ├── y_train.csv           # Training labels (species_encoded)
│       ├── X_test.csv            # Untouched test features
│       └── y_test.csv            # Untouched test labels (species_encoded)
│
├── models/
│   ├── logistic_regression.pkl   # Fitted Logistic Regression pipeline (with StandardScaler)
│   ├── decision_tree.pkl         # Fitted Decision Tree classifier
│   ├── random_forest.pkl         # Fitted Random Forest classifier
│   ├── iris_model.pkl            # Selected official best model
│   ├── label_encoder.pkl         # Dynamically fitted LabelEncoder
│   ├── similarity_scaler.pkl     # StandardScaler fitted on training features for similarity calculations
│   └── model_metadata.json       # JSON metadata including CV/test scores and training boundaries
│
├── outputs/
│   ├── model_comparison.csv      # CV comparison metrics across candidate models
│   ├── classification_report.txt # Selected model's classification report
│   ├── confusion_matrix.png      # Confusion matrix visual plot
│   └── [EDA charts]              # Distibutions, correlations, boxplots pngs
│
├── src/
│   ├── data_cleaning.py          # Dataset copy, column renames, NaNs/negative cleaning, validation
│   ├── eda.py                    # Exploratory Data Analysis & static charts generation
│   ├── train_model.py            # Train-Test splits, Stratified CV, Model Selection, direct models dump
│   ├── evaluate_model.py         # Test predictions, report printing, CM plotting
│   ├── predict.py                # Prediction service class with range checks and reliability indicators
│   ├── similarity.py             # Standardized Euclidean distance calculations
│   └── batch_predict.py          # Batch CSV input processing, validations, duplicate headers check
│
├── pages/
│   ├── 1_Dataset_Overview.py     # Dataset previews, stats tables, target distribution plot
│   ├── 2_Data_Analysis.py        # Dynamic box plots, histograms, scatters, heatmaps
│   ├── 3_Model_Performance.py    # CV tables & charts, test set report, confusion matrix image
│   ├── 4_Predict_Species.py      # Inputs, sample presets, reliability checklists, similarity match lists
│   └── 5_Batch_Prediction.py     # CSV file uploads, batch metrics, results table, distribution chart
│
├── app.py                        # Landing Home page with dynamic metrics and limitation disclaimers
├── requirements.txt              # Application library dependencies
├── README.md                     # System documentation
└── .gitignore                    # Local environment settings ignore file
```

---

## ⚙️ Backend Pipeline Execution

To run the pipeline and generate all ML models, metadata, and evaluation metrics:

1. **Activate the Virtual Environment:**
   ```cmd
   venv\Scripts\activate
   ```
2. **Install Dependencies:**
   ```cmd
   pip install -r requirements.txt
   ```
3. **Execute Pipeline Scripts:**
   ```cmd
   python src/data_cleaning.py
   python src/eda.py
   python src/train_model.py
   python src/evaluate_model.py
   ```

---

## 🖥️ Launching the Streamlit Interface

Once the backend scripts have completed and generated the models, run the following command to start the web app:

```cmd
streamlit run app.py
```

---

## 💡 System Limitations Notice
This system is built using the small Iris dataset and is intended for machine-learning demonstration and education. It is not designed for real-world botanical identification from images.
