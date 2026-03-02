import joblib

categorical_cols = joblib.load('categorical_cols.pkl')
numeric_cols = joblib.load('numeric_cols.pkl')

print("Categorical columns order:")
print(categorical_cols)

print("\nNumeric columns order:")
print(numeric_cols)

print("\nFull training column order:")
print(categorical_cols + numeric_cols)