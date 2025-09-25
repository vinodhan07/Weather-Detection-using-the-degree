import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


# Load dataset
df = pd.read_csv('weather_data.csv')
X = df[['Temp','Humidity','Wind']]
y = df['Weather']


# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y) # Hot=1, Cold=0


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)


# Build neural network model
dl_model = tf.keras.Sequential([
tf.keras.layers.Input(shape=(3,)),
tf.keras.layers.Dense(8, activation='relu'),
tf.keras.layers.Dense(4, activation='relu'),
tf.keras.layers.Dense(1, activation='sigmoid')
])


# Compile model
dl_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])


# Train model
dl_model.fit(X_train, y_train, epochs=50, verbose=1)


# Evaluate model
loss, acc = dl_model.evaluate(X_test, y_test, verbose=1)
print("Test Accuracy:", acc)


# Make a prediction using NumPy array
new_data = np.array([[20, 55, 12]])
prediction = dl_model.predict(new_data)
print("Prediction (0=Cold, 1=Hot):", prediction)