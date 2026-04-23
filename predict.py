import joblib
import numpy as np

# Load the trained model and scaler
model = joblib.load('model.joblib')
scaler = joblib.load('scaler.joblib')

def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    """
    Evaluate a student's performance based on attributes.
    Returns predicted result: 0 (fail) or 1 (pass)
    """
    # Prepare input
    input_data = np.array([[attendance, assignment, quiz, mid, study_hours]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    return int(prediction[0])

# Example usage
if __name__ == "__main__":
    # Test with sample data
    result = evaluate_student(85, 80, 75, 70, 20)
    print(f"Predicted result: {result}")