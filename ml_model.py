import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


# Load dataset
df = pd.read_csv('weather_data.csv')


# Features and labels
X = df[['Temp','Humidity','Wind']]
y = df['Weather']


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Train Decision Tree model
ml_model = DecisionTreeClassifier()
ml_model.fit(X_train, y_train)


# Test model with proper feature names to avoid warning
import pandas as pd
new_data = pd.DataFrame([[20, 55, 12]], columns=['Temp','Humidity','Wind'])
print("Prediction for Temp=20, Humidity=55, Wind=12:", ml_model.predict(new_data))
print("Accuracy on test set:", ml_model.score(X_test, y_test))