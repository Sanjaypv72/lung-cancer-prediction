Lung Cancer Survival Prediction

A Machine Learning project that predicts the survival outcome of lung cancer patients based on medical and lifestyle features. The system uses data preprocessing, feature engineering, class balancing, and multiple machine learning algorithms to analyze patient data and estimate survival probability.

 Features

Data preprocessing and cleaning
Feature engineering
Class imbalance handling using SMOTE
Training multiple ML models
Model evaluation and comparison
Patient survival prediction
 Machine Learning Models Used
Logistic Regression
Random Forest
Gradient Boosting
Support Vector Machine (SVM)
K-Nearest Neighbors (KNN)


 Technologies Used

Python
Pandas
NumPy
Scikit-learn
Imbalanced-learn
Matplotlib
Seaborn

 Project Structure
lung-cancer-prediction/
│
├── lung_cancer_data.csv
├── train_model.py
├── predict_survival.py
├── requirements.txt
│
├── lung_cancer_model.pkl
├── scaler.pkl
├── label_encoders.pkl
├── feature_names.pkl
└── target_encoder.pkl

 How to Run
Install dependencies
pip install -r requirements.txt
Train the model
python train_model.py
Run prediction
python predict_survival.py

Example Output
Prediction: Survived
Confidence: 87%

 Author

Sanjay Vanol
