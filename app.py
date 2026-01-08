import numpy as np
import pandas as pd
import streamlit as st
import sklearn.datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(page_title="Breast Cancer Prediction", layout="centered")

st.title("🧬 Breast Cancer Classification using Neural Network")
st.write("This app predicts whether a breast tumor is **Benign** or **Malignant** using a Neural Network model.")

# -------------------------------------------------
# Load and prepare dataset
# -------------------------------------------------
@st.cache_data
def load_and_prepare_data():
    breast_cancer_dataset = sklearn.datasets.load_breast_cancer()

    data_frame = pd.DataFrame(
        breast_cancer_dataset.data,
        columns=breast_cancer_dataset.feature_names
    )

    data_frame['label'] = breast_cancer_dataset.target

    X = data_frame.drop(columns='label', axis=1)
    Y = data_frame['label']

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=2
    )

    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test)

    return X_train_std, X_test_std, Y_train, Y_test, scaler, breast_cancer_dataset.feature_names

X_train_std, X_test_std, Y_train, Y_test, scaler, feature_names = load_and_prepare_data()

# -------------------------------------------------
# Build Neural Network model
# -------------------------------------------------
@st.cache_resource
def build_and_train_model(X_train_std, Y_train):
    tf.random.set_seed(3)

    model = keras.Sequential([
        keras.layers.Flatten(input_shape=(30,)),
        keras.layers.Dense(20, activation='relu'),
        keras.layers.Dense(2, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        X_train_std,
        Y_train,
        validation_split=0.1,
        epochs=10,
        verbose=0
    )

    return model

model = build_and_train_model(X_train_std, Y_train)

# -------------------------------------------------
# Sidebar input features
# -------------------------------------------------
st.sidebar.header("🧪 Input Tumor Features")

def user_input_features():
    input_data = []
    for feature in feature_names:
        value = st.sidebar.number_input(
            label=feature,
            min_value=0.0,
            value=0.0,
            step=0.01
        )
        input_data.append(value)

    return np.array(input_data)

input_data = user_input_features()

# -------------------------------------------------
# Prediction
# -------------------------------------------------
if st.sidebar.button("🔍 Predict"):
    input_data_reshaped = input_data.reshape(1, -1)
    input_data_std = scaler.transform(input_data_reshaped)

    prediction = model.predict(input_data_std)
    prediction_label = np.argmax(prediction)

    st.subheader("🧾 Prediction Result")

    if prediction_label == 0:
        st.error("🚨 The tumor is **Malignant**")
    else:
        st.success("✅ The tumor is **Benign**")

    st.write("### Prediction Probabilities")
    st.write(f"Malignant Probability: **{prediction[0][0]:.4f}**")
    st.write(f"Benign Probability: **{prediction[0][1]:.4f}**")

# -------------------------------------------------
# Model Accuracy
# -------------------------------------------------
st.subheader("📊 Model Accuracy on Test Data")
loss, accuracy = model.evaluate(X_test_std, Y_test, verbose=0)
st.write(f"Accuracy: **{accuracy * 100:.2f}%**")
