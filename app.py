import streamlit as st
import numpy as np
import pandas as pd
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Decision Tree Classification",
    layout="wide"
)

# =========================
# CSS
# =========================
st.markdown("""
<style>

h1 {
    text-align: center;
    color: #145a32;
    font-size: 45px !important;
}

.stButton > button {
    width: 100%;
    height: 50px;
    font-size: 20px !important;
}

</style>
""", unsafe_allow_html=True)

# =========================
# Dataset
# =========================
data = load_iris()

X = data.data
y = data.target

# =========================
# Train Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Scaling
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# Load Model
# =========================
model = joblib.load("models/decision_tree_classifier.pkl")

# =========================
# Predictions
# =========================
y_pred = model.predict(X_test_scaled)

# =========================
# Metrics
# =========================
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

# =========================
# Title
# =========================
st.title("Decision Tree Classification")

# =========================
# Sidebar Inputs
# =========================
st.sidebar.header("Flower Measurements")

sepal_length = st.sidebar.number_input(
    "Sepal Length",
    value=5.1
)

sepal_width = st.sidebar.number_input(
    "Sepal Width",
    value=3.5
)

petal_length = st.sidebar.number_input(
    "Petal Length",
    value=1.4
)

petal_width = st.sidebar.number_input(
    "Petal Width",
    value=0.2
)

# =========================
# Prediction
# =========================
if st.sidebar.button("Predict"):

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    classes = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    st.success(
        f"Predicted Flower: {classes[prediction[0]]}"
    )

# =========================
# Statistics
# =========================
st.subheader("Model Statistics")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Accuracy",
    f"{accuracy * 100:.2f}%"
)

col2.metric(
    "Precision",
    f"{precision * 100:.2f}%"
)

col3.metric(
    "Recall",
    f"{recall * 100:.2f}%"
)

col4.metric(
    "F1 Score",
    f"{f1 * 100:.2f}%"
)

# =========================
# Confusion Matrix
# =========================
cm = confusion_matrix(y_test, y_pred)

cm_df = pd.DataFrame(
    cm,
    columns=["Setosa", "Versicolor", "Virginica"],
    index=["Setosa", "Versicolor", "Virginica"]
)

st.subheader("Confusion Matrix")

st.dataframe(cm_df)