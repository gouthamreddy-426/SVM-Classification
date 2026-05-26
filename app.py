import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="BMI Classification using SVC",
    layout="centered"
)

# -----------------------------------
# TITLE
# -----------------------------------

st.title("BMI Classification using Support Vector Classification (SVC)")

st.write(
    "Predict BMI Category using Height, Weight and Gender"
)

# -----------------------------------
# BMI CATEGORY INDEX
# -----------------------------------

st.subheader("BMI Index Categories")

st.write("""
0 - Extremely Weak  
1 - Weak  
2 - Normal  
3 - Overweight  
4 - Obesity  
5 - Extreme Obesity
""")

# -----------------------------------
# LOAD DATA
# -----------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("bmi.csv")

df = load_data()

# -----------------------------------
# DATASET PREVIEW
# -----------------------------------

st.subheader("Dataset Preview")

st.dataframe(df.head())

# -----------------------------------
# DATA CLEANING
# -----------------------------------

st.subheader("Data Cleaning")

# Remove duplicates
df.drop_duplicates(inplace=True)

# Remove missing values
df.dropna(inplace=True)

# Reset index
df.reset_index(drop=True, inplace=True)

st.success("Data cleaned successfully")

# -----------------------------------
# CLEAN COLUMN NAMES
# -----------------------------------

df.columns = (
    df.columns
    .str.strip()
)

# -----------------------------------
# ENCODE GENDER COLUMN
# -----------------------------------

label_encoder = LabelEncoder()

df["Gender"] = label_encoder.fit_transform(
    df["Gender"]
)

# Male = 1
# Female = 0

# -----------------------------------
# FEATURES AND TARGET
# -----------------------------------

X = df[["Gender", "Height", "Weight"]]

y = df["Index"]

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# FEATURE SCALING
# -----------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# -----------------------------------
# TRAIN SVC MODEL
# -----------------------------------

model = SVC(
    kernel="rbf"
)

model.fit(X_train, y_train)

# -----------------------------------
# PREDICTIONS
# -----------------------------------

y_pred = model.predict(X_test)

# -----------------------------------
# MODEL ACCURACY
# -----------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

st.subheader("Model Accuracy")

st.metric(
    "Accuracy",
    f"{accuracy:.2f}"
)

# -----------------------------------
# CONFUSION MATRIX
# -----------------------------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred
)

fig, ax = plt.subplots()

ax.imshow(cm)

for i in range(len(cm)):
    for j in range(len(cm[0])):

        ax.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

ax.set_xlabel("Predicted")

ax.set_ylabel("Actual")

st.pyplot(fig)

# -----------------------------------
# CLASSIFICATION REPORT
# -----------------------------------

st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred
)

st.text(report)

# -----------------------------------
# USER INPUT SECTION
# -----------------------------------

st.subheader("Predict BMI Category")

gender = st.selectbox(
    "Select Gender",
    ["Male", "Female"]
)

height = st.number_input(
    "Enter Height (cm)",
    min_value=50.0,
    max_value=300.0,
    value=170.0
)

weight = st.number_input(
    "Enter Weight (kg)",
    min_value=10.0,
    max_value=300.0,
    value=70.0
)

# -----------------------------------
# ENCODE USER INPUT
# -----------------------------------

if gender == "Male":

    gender_value = 1

else:

    gender_value = 0

# -----------------------------------
# CREATE INPUT ARRAY
# -----------------------------------

input_data = np.array([
    gender_value,
    height,
    weight
]).reshape(1, -1)

# -----------------------------------
# SCALE INPUT
# -----------------------------------

input_scaled = scaler.transform(
    input_data
)

# -----------------------------------
# PREDICT BMI CATEGORY
# -----------------------------------

prediction = model.predict(
    input_scaled
)[0]

# -----------------------------------
# CATEGORY LABELS
# -----------------------------------

categories = {
    0: "Extremely Weak",
    1: "Weak",
    2: "Normal",
    3: "Overweight",
    4: "Obesity",
    5: "Extreme Obesity"
}

# -----------------------------------
# PREDICTION BUTTON
# -----------------------------------

if st.button("Predict BMI Index"):

    st.success(
        f"Predicted Category: {categories[prediction]}"
    )