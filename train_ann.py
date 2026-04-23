import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# Task 3: Data Preprocessing
print("Task 3: Data Preprocessing")

# Load the Excel file
df = pd.read_excel('synthetic_student_data (4).xlsx')

# Separate X and y
X = df.drop('result', axis=1)
y = df['result']

# Split dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Apply scaling using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data preprocessing completed.")
print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")

# Task 4: Build ANN Model
print("\nTask 4: Build ANN Model")

# Design ANN with input layer (5 features), 1 hidden layer with 10 neurons, output layer
model = MLPClassifier(hidden_layer_sizes=(10,), activation='relu', solver='adam', max_iter=1000, random_state=42)

print("ANN model created with 1 hidden layer of 10 neurons.")

# Task 5: Train the Model
print("\nTask 5: Train the Model")

model.fit(X_train_scaled, y_train)
print("Model training completed.")

# Task 6: Evaluate Model
print("\nTask 6: Evaluate Model")

y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print("Confusion Matrix:")
print(conf_matrix)
print("Classification Report:")
print(class_report)

# Task 7: Create Evaluation Function
print("\nTask 7: Create Evaluation Function")

def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    # Prepare input
    input_data = np.array([[attendance, assignment, quiz, mid, study_hours]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    return int(prediction[0])

print("Evaluation function defined.")

# Task 8: Save Model
print("\nTask 8: Save Model")

joblib.dump(model, 'model.joblib')
joblib.dump(scaler, 'scaler.joblib')

print("Model and scaler saved.")

# Test the function
print("\nTesting evaluation function with sample data:")
sample_pred = evaluate_student(85, 80, 75, 70, 20)
print(f"Sample prediction: {sample_pred}")