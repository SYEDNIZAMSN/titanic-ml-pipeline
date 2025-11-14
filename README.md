# Titanic ML Pipeline

## Project Description
This project classifies Titanic passengers' survival using a K-Nearest Neighbors (KNN) model with a custom preprocessing pipeline.  
The pipeline handles missing values, outliers, scaling, and encoding to improve model performance. Hyperparameter tuning is applied using GridSearchCV.

## Dataset
- Source: Seaborn Titanic dataset
- Features used: Numeric and categorical features after dropping irrelevant columns.

## Preprocessing
### Numeric Features:
- Outlier handling using a custom transformer (`VisualOutlierHandler`)
- Imputation of missing values (mean strategy)
- Standard scaling

### Categorical Features:
- Imputation of missing values (most frequent strategy)
- One-hot encoding

## Model
- Algorithm: K-Nearest Neighbors (KNN)
- Hyperparameter tuning with GridSearchCV
  - `n_neighbors`: 1 to 10
  - `weights`: uniform, distance
  - `p`: 1, 2, 3

## Evaluation
- Metrics used:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - Confusion Matrix

## How to Run
1. Clone the repository:
```bash
git clone https://github.com/your-username/titanic-ml-pipeline.git
Navigate to the project directory:

bash
Copy code
cd titanic-ml-pipeline
Run the Python script:

bash
Copy code
python titanic_knn_pipeline.py
Results
The model outputs evaluation metrics on the test set and displays histograms of numeric features with skewness analysis.

Notes
Ensure all required libraries are installed (numpy, pandas, seaborn, scikit-learn, matplotlib).

The script automatically calculates the subplot grid for numeric features.
