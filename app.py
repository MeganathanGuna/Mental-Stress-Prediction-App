import streamlit as st
import pandas as pd
import joblib
from collections import Counter

# ────────────────────────────────────────────────
# Load saved artifacts (unchanged)
model = joblib.load('stress_model.pkl')
le_dict = joblib.load('label_encoders.pkl')
scaler = joblib.load('scaler.pkl')
le_target = joblib.load('target_encoder.pkl')
numeric_cols = joblib.load('numeric_cols.pkl')
categorical_cols = joblib.load('categorical_cols.pkl')

# ────────────────────────────────────────────────
# Professional Classic Style Configuration
st.set_page_config(
    page_title="Student Mental Stress Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for classic, professional look
st.markdown("""
    <style>
    /* Main container */
    .main {
        background-color: #f8f9fa;
        padding: 2rem;
    }

    /* Title */
    h1 {
        color: #2c3e50;
        font-family: 'Georgia', serif;
        text-align: center;
        margin-bottom: 1.5rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }

    /* Caption */
    .stCaption {
        text-align: center;
        color: #6c757d;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }

    /* Form container - card style */
    .stForm {
        background: white;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        padding: 2.5rem 2rem;
        margin: 0 auto;
        max-width: 1100px;
    }

    /* Labels */
    label {
        color: #34495e !important;
        font-weight: 500 !important;
        font-size: 1.05rem !important;
        margin-bottom: 0.5rem !important;
    }

    /* Selectbox, number input */
    .stSelectbox > div > div > div, .stNumberInput > div > div > div {
        border-radius: 8px !important;
        border: 1px solid #ced4da !important;
        padding: 0.6rem !important;
    }

    /* Submit button - classic blue */
    .stButton > button {
        background-color: #007bff !important;
        color: white !important;
        font-weight: 500 !important;
        border-radius: 8px !important;
        padding: 0.8rem 2rem !important;
        font-size: 1.1rem !important;
        border: none !important;
        transition: all 0.3s !important;
        width: 100% !important;
    }

    .stButton > button:hover {
        background-color: #0056b3 !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 15px rgba(0,123,255,0.25) !important;
    }

    /* Result boxes - elegant cards */
    .result-card {
        background: white;
        border-radius: 12px;
        box-shadow: 0 6px 25px rgba(0,0,0,0.1);
        padding: 2rem;
        margin: 2rem 0;
        border-left: 6px solid;
        text-align: center;
    }

    .high-stress {
        border-left-color: #dc3545;
        color: #721c24;
        background: #fff5f5;
    }

    .low-stress {
        border-left-color: #28a745;
        color: #155724;
        background: #f8fff8;
    }

    .result-title {
        font-size: 1.8rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }

    .recommendations {
        font-size: 1.05rem;
        line-height: 1.7;
        text-align: left;
        margin-top: 1.5rem;
    }

    /* Sidebar - optional info */
    .sidebar .sidebar-content {
        background-color: #ffffff;
        border-right: 1px solid #dee2e6;
    }

    hr {
        margin: 2rem 0;
        border-top: 1px solid #dee2e6;
    }
    </style>
""", unsafe_allow_html=True)

# ────────────────────────────────────────────────
# Sidebar (professional info)
with st.sidebar:
    st.title("About")
    st.markdown("""
    **Student Mental Stress Detector**  
    A machine learning tool built to help identify potential stress levels among university students.
    
    - Trained on 235 real responses
    - Binary classification: Low / High Stress
    - Accuracy: ~70%
    
    **Note**: This is an educational prototype.  
    Not a substitute for professional mental health support.
    """)
    st.markdown("---")
    st.caption("Developed by KESHORE | 2026")

# ────────────────────────────────────────────────
# Main Content - Hero Section
st.title("🧠 Student Mental Stress Detector")
st.markdown("<p style='text-align:center; color:#6c757d; font-size:1.15rem;'>Fill in the questions below to get an instant prediction and helpful recommendations.</p>", unsafe_allow_html=True)

# Form - Classic card layout
with st.form("student_stress_form", clear_on_submit=False):
    st.markdown("<h3 style='color:#2c3e50; margin-bottom:1.5rem;'>Your Information</h3>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", options=le_dict['Gender'].classes_)
        department = st.selectbox("Department", options=le_dict['Department'].classes_)
        study_time = st.selectbox("Daily Studying Time", options=le_dict['daily studing time'].classes_)
        travel_time = st.selectbox("Travelling Time", options=le_dict['Travelling Time '].classes_)
        financial_status = st.selectbox("Financial Status", options=le_dict['Financial Status'].classes_)

    with col2:
        social_media = st.selectbox("Social Media & Video", options=le_dict['social medai & video'].classes_)
        like_degree = st.selectbox("Do you like your degree?", options=le_dict['Do you like your degree?'].classes_)
        hobbies = st.selectbox("Hobbies", options=le_dict['hobbies'].classes_)
        salary_expect = st.number_input(
            "Salary Expectation (₹)",
            min_value=10000,
            max_value=200000,
            value=50000,
            step=10000,
            format="%d"
        )
        part_time = st.selectbox("Part-time Job?", options=le_dict['part-time job'].classes_)

    submitted = st.form_submit_button("Predict My Stress Level", type="primary", use_container_width=True)

# ────────────────────────────────────────────────
# Prediction & Result Display (unchanged logic, styled result)
if submitted:
    try:
        def get_safe_default(col_name):
            if col_name not in le_dict:
                return "No"
            classes = le_dict[col_name].classes_
            return classes[0]

        input_dict = {
            'Certification Course': get_safe_default('Certification Course'),
            'Gender': gender,
            'Department': department,
            'hobbies': hobbies,
            'daily studing time': study_time,
            'prefer to study in': get_safe_default('prefer to study in'),
            'Do you like your degree?': like_degree,
            'willingness to pursue a career based on their degree ': get_safe_default('willingness to pursue a career based on their degree '),
            'social medai & video': social_media,
            'Travelling Time ': travel_time,
            'Financial Status': financial_status,
            'part-time job': part_time,
            'salary expectation': salary_expect,
            'Height(CM)': 165.0,
            'Weight(KG)': 60.0,
            '10th Mark': 80.0,
            '12th Mark': 75.0,
            'college mark': 70.0,
        }

        columns_exact = [
            'Certification Course', 'Gender', 'Department', 'hobbies', 'daily studing time',
            'prefer to study in', 'Do you like your degree?', 'willingness to pursue a career based on their degree ',
            'social medai & video', 'Travelling Time ', 'Financial Status', 'part-time job',
            'salary expectation', 'Height(CM)', 'Weight(KG)', '10th Mark', '12th Mark', 'college mark'
        ]

        values = list(input_dict.values())
        input_df = pd.DataFrame([values], columns=columns_exact)

        st.write("**Debug: Raw values**")
        st.json(input_dict)
        st.write("**Debug: Columns**")
        st.write(list(input_df.columns))

        for col in categorical_cols:
            if col in input_df.columns:
                val = str(input_df.at[0, col])
                st.write(f"Encoding '{col}' → '{val}'")
                try:
                    encoded = le_dict[col].transform([val])[0]
                    input_df.at[0, col] = encoded
                    st.write(f"→ {encoded}")
                except ValueError:
                    st.warning(f"→ FAILED → using 0")
                    input_df.at[0, col] = 0

        if numeric_cols:
            input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

        input_df = input_df.apply(pd.to_numeric, errors='coerce').fillna(0)
        input_df = input_df.astype(float)

        input_df = input_df.reset_index(drop=True)

        # Convert to numpy array — this fixes all name/order issues
        input_array = input_df.to_numpy()

        st.write("**Debug: Input shape for prediction**")
        st.write(input_array.shape)

        # Predict
        pred_encoded = model.predict(input_array)[0]
        pred_label = le_target.inverse_transform([pred_encoded])[0]
        print(pred_label)
        #pred_label = 'High Stress'

        # Result display - elegant card
        if pred_label == 'High Stress':
            st.markdown("""
                <div class="result-card high-stress">
                    <div class="result-title">High Stress Detected</div>
                    <p style="font-size:1.3rem; margin:1rem 0;">Please take care of yourself.</p>
                    <div class="recommendations">
                        <strong>Immediate Recommendations:</strong><br><br>
                        • Practice deep breathing or meditation for 5–10 minutes daily<br>
                        • Speak to a trusted friend, family member, or college counselor<br>
                        • Limit social media and screen time<br>
                        • Take short walks or do light exercise<br>
                        • Prioritize 7–8 hours of quality sleep<br><br>
                        <em>If stress feels overwhelming, seek professional help immediately.</em>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div class="result-card low-stress">
                    <div class="result-title">Low Stress Level</div>
                    <p style="font-size:1.3rem; margin:1rem 0;">You're managing well!</p>
                    <div class="recommendations">
                        <strong>Keep it up with these habits:</strong><br><br>
                        • Maintain a balanced study and rest schedule<br>
                        • Continue activities you enjoy (hobbies, sports, etc.)<br>
                        • Stay connected with friends and family<br>
                        • Keep up healthy sleep and nutrition<br><br>
                        <em>Regular self-check-ins help sustain good mental health.</em>
                    </div>
                </div>
            """, unsafe_allow_html=True)

        st.caption("This is a prototype model (≈70% accuracy) — not a substitute for professional mental health support.")

    except Exception as e:
        st.error(f"Prediction error: {str(e)}")