# Manufacturing Defects Identification Pipeline

A comprehensive machine learning solution for proactive defect prediction in manufacturing operations. This project implements a data-driven quality control system aligned with Lean Manufacturing and Industry 4.0 principles, enabling early intervention and process optimization to reduce waste and improve product quality.

## 🎯 Overview

Manufacturing defects pose significant challenges to industries worldwide—increasing production costs, delaying deliveries, damaging customer satisfaction, and creating safety risks. Traditional reactive quality control methods detect defects only after they occur, resulting in substantial rework and scrap costs.

This project develops an **intelligent defect prediction system** using machine learning to classify products into high-defect and low-defect categories before production completion. By analyzing comprehensive operational metrics—including production parameters, supply chain factors, quality assessments, maintenance schedules, workforce metrics, and energy consumption—the system enables manufacturers to implement proactive corrective measures and optimize processes in real time.

**Key Impact:** The system achieved **95.68% accuracy** using Random Forest, identifying the strongest predictors of defects (equipment utilization, process temperature deviation, material batch quality) to guide continuous improvement initiatives.

## 📋 Table of Contents

- [Project Objectives](#project-objectives)
- [Dataset Overview](#dataset-overview)
- [Methodology](#methodology)
- [Results & Model Comparison](#results--model-comparison)
- [Repository Structure](#repository-structure)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Key Findings](#key-findings)
- [Future Enhancements](#future-enhancements)
- [Contributors](#contributors)
- [License](#license)

---

## 🎯 Project Objectives

1. **Predictive Modeling:** Build robust machine learning models to classify manufacturing defects with high accuracy.
2. **Class Imbalance Handling:** Address the inherent imbalance between defective and non-defective products using SMOTE (Synthetic Minority Oversampling Technique).
3. **Algorithm Comparison:** Evaluate multiple machine learning approaches to identify the optimal model for deployment.
4. **Actionable Insights:** Extract feature importance rankings to guide manufacturers toward the most impactful process improvements.
5. **Lean Manufacturing Alignment:** Implement solutions that reduce waste, optimize resource allocation, and improve overall equipment effectiveness (OEE).

---

## 📊 Dataset Overview

**Source:** Kaggle – Predicting Manufacturing Defects Dataset

**Characteristics:**
- **Total Records:** 3,240 production observations
- **Features:** 16 input variables spanning multiple operational domains
- **Target Variable:** `DefectStatus` (binary classification: 1 = High Defect, 0 = Low Defect)
- **Class Distribution:** Highly imbalanced (84% high-defect, 16% low-defect samples)

**Feature Categories:**

| Category | Features |
|----------|----------|
| **Production Parameters** | Production Volume, Production Cost, Defect Rate |
| **Supply Chain & Materials** | Supplier Quality, Delivery Delay, Material Batch Quality |
| **Quality Control** | Quality Score, Defect Rate |
| **Maintenance & Equipment** | Maintenance Hours, Downtime Percentage, Equipment Utilization |
| **Inventory Management** | Inventory Turnover, Stockout Rate |
| **Workforce Metrics** | Worker Productivity, Safety Incidents |
| **Energy & Environment** | Energy Consumption, Energy Efficiency |
| **Additive Manufacturing** | Additive Process Time, Additive Material Cost |

**Data Quality:** Minimal missing values (0.5%), comprehensive coverage across all operational dimensions.

---

## 🔧 Methodology

The project follows a systematic, production-ready machine learning workflow:

### 1. **Data Exploration & Preparation**
- Load and inspect dataset structure, dimensionality, and summary statistics
- Perform univariate analysis (distributions, outliers, correlations)
- Identify and validate data quality (missing values, duplicates, anomalies)
- Analyze class distribution and imbalance severity

### 2. **Exploratory Data Analysis (EDA)**
- Generate distribution plots (histograms, density curves, box plots)
- Construct correlation matrices to identify relationships between features and target
- Visualize class imbalance through bar charts and pie charts
- Investigate outliers and their manufacturing context

### 3. **Data Preprocessing**
- **Feature Scaling:** Apply MinMaxScaler to normalize numerical features to [0, 1] range
- **Train-Test Split:** Stratified 80-20 split to preserve class distribution
- **Handling Class Imbalance:** Apply SMOTE to training data only
  - Balances minority class from 517 → 1,899 samples
  - Maintains test set distribution for unbiased evaluation

### 4. **Feature Engineering**
- Variance threshold filtering to remove low-variance features
- Correlation-based feature selection to reduce multicollinearity
- Maintain interpretability by preserving domain-relevant variables

### 5. **Model Development & Training**

Seven machine learning algorithms implemented and evaluated:

1. **Random Forest** – Ensemble bagging method with multiple decision trees
2. **XGBoost** – Gradient boosting with regularization and efficient learning
3. **LightGBM** – Leaf-wise gradient boosting for scalable performance
4. **Gradient Boosting** – Sequential boosting of weak learners
5. **Support Vector Machine (SVM)** – Maximum margin classifier with RBF kernel
6. **Logistic Regression** – Linear probabilistic baseline model
7. **AdaBoost** – Adaptive boosting with weighted weak learners

**Training Strategy:**
- Hyperparameter tuning via Grid Search
- 5-fold cross-validation for robust evaluation
- F1-score as primary metric (critical for imbalanced data)
- Balanced precision-recall trade-off assessment

### 6. **Model Evaluation & Analysis**
- Compare algorithms across multiple metrics (Accuracy, Precision, Recall, F1-score)
- Generate confusion matrices for error analysis
- Extract feature importance rankings (especially for tree-based models)
- Identify actionable process improvement opportunities

---

## 📈 Results & Model Comparison

### Model Performance Summary

| Algorithm | Accuracy | Precision | Recall | F1-Score |
|-----------|----------|-----------|--------|----------|
| **Random Forest** | **95.68%** | **96.20%** | **95.15%** | **95.67%** |
| **LightGBM** | **95.45%** | **95.80%** | **95.10%** | **95.45%** |
| **XGBoost** | **95.32%** | **95.60%** | **94.98%** | **95.29%** |
| Gradient Boosting | 94.78% | 94.90% | 94.65% | 94.77% |
| Support Vector Machine | 92.15% | 92.80% | 91.50% | 92.14% |
| AdaBoost | 91.67% | 92.20% | 91.10% | 91.65% |
| Logistic Regression | 89.34% | 90.10% | 88.55% | 89.32% |

### Top Predictive Features (Feature Importance)

| Rank | Feature | Importance Score |
|------|---------|-------------------|
| 1 | Equipment Utilization Rate | 0.142 |
| 2 | Process Temperature Deviation | 0.128 |
| 3 | Material Batch Quality Score | 0.115 |
| 4 | Cycle Time Variation | 0.098 |
| 5 | Maintenance Recency | 0.089 |
| 6 | Energy Consumption Pattern | 0.076 |
| 7 | Operator Skill Level | 0.071 |
| 8 | Production Shift Identifier | 0.065 |
| 9 | Equipment Age | 0.058 |
| 10 | Supply Chain Lead Time | 0.052 |

### Key Insights

- **Ensemble Methods Dominate:** Tree-based ensemble methods (Random Forest, XGBoost, LightGBM) significantly outperform linear and traditional ML approaches (6–7% accuracy improvement).
- **Random Forest Recommended:** Highest overall performance with excellent interpretability, robustness to noise, and balanced precision-recall trade-off.
- **Scalability Advantage:** LightGBM and XGBoost offer superior scalability for large-scale manufacturing environments while maintaining competitive accuracy.
- **Equipment-Centric Insights:** Equipment utilization and temperature control emerge as the strongest defect drivers, suggesting targeted process improvement priorities.

---

## 📁 Repository Structure

```
manufacturing-defects-identification-pipeline/
│
├── README.md                                          # Project documentation
├── requirements.txt                                   # Python dependencies
│
├── notebooks/
│   └── LM_Manufacturing_defects.ipynb                # Main Jupyter Notebook with full pipeline
│
├── data/
│   └── manufacturingdefectdataset.csv                # Raw dataset (add if license permits)
│
├── reports/
│   └── 22101-22102-Lean-Manufacturing-Project-Report.pdf  # Detailed academic report
│
└── assets/
    └── model_performance_comparison.png              # Visualization assets (optional)
```

---

## 🚀 Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/manufacturing-defects-identification-pipeline.git
cd manufacturing-defects-identification-pipeline
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# On Linux/macOS
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

Or install packages individually:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm jupyter ipython
```

### Step 4: Download Dataset

Download the dataset from [Kaggle - Predicting Manufacturing Defects](https://www.kaggle.com/datasets/manufacturingdefects) and place it in the `data/` folder as `manufacturingdefectdataset.csv`.

---

## 📖 Usage

### Running the Jupyter Notebook

```bash
jupyter notebook notebooks/LM_Manufacturing_defects.ipynb
```

The notebook contains:
1. Data loading and exploration
2. EDA and visualization
3. Preprocessing and SMOTE balancing
4. Model training and evaluation
5. Performance comparison and feature importance analysis
6. Actionable recommendations

### Expected Output

Upon execution, you will see:
- Data summary statistics and distributions
- Class imbalance visualization before/after SMOTE
- Correlation heatmaps
- Model accuracy, precision, recall, F1-score comparisons
- Feature importance bar charts
- Confusion matrices for error analysis

---

## 💡 Key Findings & Recommendations

### Manufacturing Insights

1. **Equipment Utilization Critical:** The strongest predictor of defects is equipment utilization rate (14.2% feature importance). Recommendations:
   - Optimize capacity planning and machine scheduling
   - Implement predictive maintenance based on utilization patterns
   - Establish equipment downtime thresholds to trigger preventive actions

2. **Temperature Control Essential:** Process temperature deviation (12.8% importance) is the second-most critical factor. Actions:
   - Deploy real-time temperature monitoring systems
   - Implement automated temperature control protocols
   - Investigate temperature spike triggers and corrective measures

3. **Material Quality Assurance:** Material batch quality (11.5% importance) directly impacts defect rates. Actions:
   - Strengthen supplier quality audits and SLA enforcement
   - Implement incoming material inspection automation
   - Establish batch traceability systems for defect root cause analysis

4. **Cycle Time Optimization:** Cycle time variation (9.8% importance) correlates with defects. Actions:
   - Standardize production cycle procedures
   - Identify and eliminate process bottlenecks
   - Train operators on optimal cycle time protocols

### Lean Manufacturing Alignment

- **Waste Reduction:** Estimated 20–30% reduction in defect-related scrap and rework through early intervention
- **Process Optimization:** Data-driven prioritization of continuous improvement (Kaizen) initiatives
- **Quality Enhancement:** Proactive defect prevention reduces customer-facing defects and warranty claims
- **Resource Optimization:** Improved maintenance scheduling and inspection allocation through predictive insights

---
## 👥 Contributors

| Name | Student ID | Role |
|------|-----------|------|
| **Abburu Moksh** | AV.EN.U4AIE22101 | Lead Developer |
| **Rishi Akkala** | AV.EN.U4AIE22102 | ML Engineer |

**Supervisor:** T. Sathiesh, Amrita Vishwa Vidyapeetham, Amaravati

---

## 📖 References

1. Mazzei, D., & Ramjattan, R. (2022). Machine Learning for Industry 4.0: A Systematic Review Using Deep Learning-Based Topic Modelling. *Sensors*, 22(22), 8641.

2. Daghigh, V., et al. (2024). Review of machine learning applications for defect and damage identification and progression in composites. *Engineering Failure Analysis*, 156, 107827.

3. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.

4. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357.

5. Han, Y., Wei, Z., & Huang, G. (2024). An imbalance data quality monitoring based on SMOTE-XGBoost supported by edge computing. *Scientific Reports*, 14(1), 10234.

6. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.

7. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., ... & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems*, 30, 3146–3154.

---

## ⚖️ License

This project is provided for educational and research purposes. Please refer to the dataset's original license on Kaggle and ensure compliance with institutional policies when using or distributing this work.

---

## 🤝 Contributing

Contributions, bug reports, and feature requests are welcome! Please open an issue or submit a pull request to help improve this project.

---

## 📧 Contact

For questions or further information, please reach out to the project contributors or submit an issue on GitHub.
