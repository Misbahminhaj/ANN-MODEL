import pandas as pd

# Load the Excel file
df = pd.read_excel('synthetic_student_data (4).xlsx')

# Display first 5 rows
print("First 5 rows:")
print(df.head())

# Display column names
print("\nColumn names:")
print(df.columns.tolist())

# Display shape of dataset
print("\nShape of dataset:")
print(df.shape)

# Identify input features (X) and target variable (y)
# Assuming 'result' is the target, and others are features
X = df.drop('result', axis=1)
y = df['result']

print("\nInput features (X):")
print(X.columns.tolist())
print("\nTarget variable (y):")
print('result')

# Explain what each column represents
print("\nExplanation of columns:")
print("- attendance: Percentage of classes attended")
print("- assignment: Score in assignments")
print("- quiz: Score in quizzes")
print("- mid: Score in mid-term exam")
print("- study_hours: Hours spent studying per week")
print("- result: Final performance result (likely binary: pass/fail or 0/1)")

# Determine if classification or regression
print("\nProblem type:")
unique_results = y.unique()
print(f"Unique values in result: {unique_results}")
if len(unique_results) == 2:
    print("This is a binary classification problem.")
else:
    print("This could be multi-class classification or regression.")