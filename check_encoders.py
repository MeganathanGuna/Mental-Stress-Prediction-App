import joblib

try:
    le_dict = joblib.load('label_encoders.pkl')
    print("All encoded column names (keys in le_dict):")
    print(list(le_dict.keys()))
    
    print("\nLooking for salary-related keys:")
    for key in le_dict.keys():
        if 'salary' in key.lower():
            print(f"→ '{key}'")
            print("Classes:", le_dict[key].classes_.tolist())
except Exception as e:
    print("Error loading:", str(e))