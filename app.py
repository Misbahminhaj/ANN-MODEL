import streamlit as st
from predict import evaluate_student

st.title("ANN-Based Student Performance Evaluator")

st.write("Enter the student's attributes to predict performance:")

attendance = st.number_input("Attendance (%)", min_value=0, max_value=100, value=80)
assignment = st.number_input("Assignment Score", min_value=0, max_value=100, value=75)
quiz = st.number_input("Quiz Score", min_value=0, max_value=100, value=70)
mid = st.number_input("Mid-term Score", min_value=0, max_value=100, value=65)
study_hours = st.number_input("Study Hours per Week", min_value=0, value=15)

if st.button("Evaluate"):
    result = evaluate_student(attendance, assignment, quiz, mid, study_hours)
    if result == 1:
        st.success("Predicted Result: Pass")
        st.write("The student is predicted to pass based on the ANN model.")
    else:
        st.error("Predicted Result: Fail")
        st.write("The student is predicted to fail based on the ANN model.")

st.write("---")
st.write("This app uses an Artificial Neural Network trained on student data to predict performance.")