import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

# ====================== 1. LOAD DATA ======================
df = pd.read_csv('data/Student Attitude and Behavior.csv')

print("Actual column names in CSV:")
print(df.columns.tolist())

print("\nDataset Shape:", df.shape)

original_target = 'Stress Level '  # exact name with trailing space

print("\n=== Original Stress Level Distribution ===")
print(df[original_target].value_counts(dropna=False))

# ====================== 2. CREATE BINARY TARGET ======================
stress_mapping = {
    'Good':     'Low Stress',
    'fabulous': 'Low Stress',
    'Bad':      'High Stress',
    'Awful':    'High Stress'
}

df['stress_category'] = df[original_target].map(stress_mapping)

print("\n=== Binary Stress Distribution ===")
print(df['stress_category'].value_counts(dropna=False))
print(df['stress_category'].value_counts(normalize=True) * 100)

target = 'stress_category'
df = df.dropna(subset=[target])

# ====================== 3. EDA ======================
plt.figure(figsize=(7, 4))
sns.countplot(x=target, data=df, palette='viridis', order=['Low Stress', 'High Stress'])
plt.title('Binary Stress Level Distribution')
plt.savefig('binary_stress_distribution.png')
plt.show()

# ====================== 4. PREPROCESSING ======================
X = df.drop([original_target, target], axis=1)
y = df[target]

categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
print("\nCategorical columns:", categorical_cols)

le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    le_dict[col] = le

le_target = LabelEncoder()
y = le_target.fit_transform(y)
print("\nTarget mapping:", dict(zip(le_target.classes_, range(len(le_target.classes_)))))

real_numeric_cols = [
    'Height(CM)', 'Weight(KG)', '10th Mark', '12th Mark', 'college mark', 'salary expectation'
]
real_numeric_cols = [c for c in real_numeric_cols if c in X.columns]
print("\nNumerical columns to scale:", real_numeric_cols)

scaler = StandardScaler()
if real_numeric_cols:
    X[real_numeric_cols] = scaler.fit_transform(X[real_numeric_cols])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("\nTrain shape:", X_train.shape, "  Test shape:", X_test.shape)

# ====================== 5. APPLY SMOTE ======================
print("\nApplying SMOTE to balance classes...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("After SMOTE - train class distribution:")
print(pd.Series(y_train_res).value_counts())

# ====================== 6. TRAIN MODELS ======================
models = {
    'RandomForest_balanced': RandomForestClassifier(
        n_estimators=500,
        class_weight='balanced_subsample',
        max_depth=10,
        min_samples_leaf=2,
        random_state=42
    ),
    'XGBoost': XGBClassifier(
        eval_metric='logloss',
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
}

best_acc = 0
best_name = ""
best_model = None

for name, model in models.items():
    # Train on SMOTE data
    model.fit(X_train_res, y_train_res)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n=== {name} Accuracy: {acc:.4f} ===")
    print(classification_report(y_test, y_pred, target_names=le_target.classes_, digits=3))
    
    if acc > best_acc:
        best_acc = acc
        best_name = name
        best_model = model

# Save artifacts
joblib.dump(best_model,          'stress_model.pkl')
joblib.dump(le_dict,             'label_encoders.pkl')
joblib.dump(scaler,              'scaler.pkl')
joblib.dump(le_target,           'target_encoder.pkl')
joblib.dump(real_numeric_cols,   'numeric_cols.pkl')
joblib.dump(target,              'target_name.pkl')
joblib.dump(categorical_cols,    'categorical_cols.pkl')

print(f"\nBest model: {best_name} with accuracy {best_acc:.4f}")
print("All files saved successfully.")