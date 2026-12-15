import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
import pickle
import tensorflow as tf

## Load the trained model
model = tf.keras.models.load_model('churn_model.h5')

## Load the scaler and encoder
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    encoder = pickle.load(f)

with open('onehot_encoder.pkl', 'rb') as f:
    onehot_encoder = pickle.load(f)


## streamlit app
st.title("Customer Churn Prediction")

## User input
credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)
geography = st.selectbox("Geography", onehot_encoder.categories_[0])
gender = st.selectbox("Gender", encoder.classes_)
age = st.slider("Age", min_value=18, max_value=100, value=30)
tenure = st.slider("Tenure", min_value=0, max_value=10, value=0)
balance = st.number_input("Balance", min_value=0, value=0)
num_of_products = st.slider("Number of Products", min_value=1, max_value=4, value=1)
has_credit_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])
estimated_salary = st.number_input("Estimated Salary", min_value=0, value=0)


## Prepare the input data
input_data = pd.DataFrame({
    
    'CreditScore': [credit_score],
    'Geography': [geography],
    'Gender': [gender],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_credit_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})


## one-hot encode the geography column
geo_encoded = onehot_encoder.transform([input_data['Geography']]).toarray()
geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder.get_feature_names_out(['Geography']))

## Encode the gender column
input_data['Gender'] = encoder.transform(input_data['Gender'])

## Combine the encoded geography columns with the input dataframe
input_df = pd.concat([input_data.drop('Geography', axis=1), geo_encoded_df], axis=1)

## Scale the input data
input_scaled = scaler.transform(input_df)

## Predict churn probability
prediction = model.predict(input_scaled)
prediction_proba = prediction[0][0]

st.write(f'Churn Probability: {prediction_proba:.2f}')

## Display the prediction result
if prediction_proba > 0.5:
    st.success(f"The customer is likely to churn with a probability of {prediction_proba:.2f}.")

else:
    st.success(f"The customer is unlikely to churn with a probability of {prediction_proba:.2f}.")