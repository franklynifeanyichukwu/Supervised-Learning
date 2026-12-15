📊 Customer Churn Prediction System

Project 1: Customer Churn Prediction (Supervised Learning)

Project Overview

Customer Churn Prediction is a Machine Learning project designed to identify customers who are likely to stop using a company's services.

The project uses customer demographic information, account details, subscribed services, and billing information to predict whether a customer is likely to leave or remain with a business.

The goal is to help businesses identify customers at risk of leaving and develop strategies to improve customer retention.

🎯 Project Objectives

- Explore and understand customer data.
- Clean and prepare the dataset.
- Handle missing values and incorrect data types.
- Encode categorical variables and scale numerical features.
- Train and compare Logistic Regression and Random Forest models.
- Evaluate model performance using accuracy, precision, recall, F1-score, and a confusion matrix.
- Deploy the trained model using Streamlit.

📂 Dataset

Dataset: Telco Customer Churn

Source: Kaggle

"Download the Telco Customer Churn Dataset" (https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Dataset information:

- 7,043 customer records.
- 21 original columns.
- Customer demographics, services, contracts, and billing information.
- Target variable: Churn.

⚙️ Data Preprocessing

The following preprocessing steps were performed:

1. Converted "TotalCharges" from text to numeric.
2. Handled missing values using imputation.
3. Removed the unnecessary customer ID column.
4. Encoded the target variable (Yes = 1, No = 0).
5. Applied One-Hot Encoding to categorical features.
6. Applied StandardScaler to numerical features.
7. Split the dataset into training and testing sets.

🤖 Machine Learning Models

Two classification algorithms were trained and compared:

- Logistic Regression
- Random Forest Classifier

Random Forest was selected as the final model because it achieved a higher recall for the churn class.

📈 Model Evaluation

The models were evaluated using accuracy, precision, recall, and F1-score.

Model| Accuracy| Precision| Recall| F1-score
Logistic Regression| 80.55%| 65.72%| 55.88%| 60.40%
Random Forest| 76.37%| 54.85%| 62.03%| 58.22%

Selected Model: Random Forest

The Random Forest model achieved a churn recall of 62.03%.

This means the model correctly identified approximately 62 out of every 100 actual customers who left in the test dataset.

🌐 Streamlit Web Application

The project includes an interactive Streamlit application.

Users can enter customer information, including:

- Gender and senior citizen status.
- Partner and dependent information.
- Customer tenure.
- Internet and phone services.
- Contract type.
- Payment method.
- Monthly and total charges.

After submitting the information, the application displays:

- Whether the customer is likely to leave or stay.
- The estimated churn probability.

🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Streamlit

📁 Project Structure

Customer-Churn-Prediction/
│
├── streamlit_app.py
├── customer_churn.ipynb
├── requirements.txt
├── README.md
├── Telco_Customer_Churn.csv
│
└── models/
    └── churn_model.pkl

🚀 How to Run the Project

1. Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate into the project folder:

cd Customer-Churn-Prediction

3. Install the required packages:

pip install -r requirements.txt

4. Run the Streamlit application:

streamlit run streamlit_app.py

💡 Business Value

Customer churn can negatively affect business revenue and customer relationships.

This project demonstrates how Machine Learning can help businesses identify customers at risk of leaving, understand customer behaviour, and make better customer retention decisions.

👨‍💻 Project Information

Project: Customer Churn Prediction

Track: Artificial Intelligence and Machine Learning

Learning Type: Supervised Learning

Algorithm: Random Forest and Logistic Regression

Deployment: Streamlit Community Cloud