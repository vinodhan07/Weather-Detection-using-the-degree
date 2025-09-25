import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# Load dataset
df = pd.read_csv('weather_data.csv')
X = df[['Temp','Humidity','Wind']]
y = df['Weather']

# Train ML model
ml_model = DecisionTreeClassifier()
ml_model.fit(X, y)

st.title("🌦️ Weather Prediction App")
st.write("Enter weather features to predict if it's Hot or Cold")

temp = st.number_input('Temperature (°C)', min_value=-50, max_value=50, value=20)
humidity = st.number_input('Humidity (%)', min_value=0, max_value=100, value=50)
wind = st.number_input('Wind Speed (km/h)', min_value=0, max_value=200, value=10)

if st.button('Predict'):
    input_data = pd.DataFrame([[temp, humidity, wind]], columns=['Temp','Humidity','Wind'])
    prediction = ml_model.predict(input_data)[0]
    st.success(f'The predicted weather is: {prediction}')
