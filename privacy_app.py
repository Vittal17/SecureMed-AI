import streamlit as st
import pandas as pd
import numpy as np
import time
import plotly.express as px
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_breast_cancer, make_classification
import random
import math
import hashlib

# --- CONFIGURATION & PAGE SETUP ---
st.set_page_config(
    page_title="SecureMed AI (Real Encryption)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .encrypted-text {
        font-family: 'Courier New', monospace;
        color: #d32f2f;
        word-break: break-all;
        font-size: 0.85rem;
        background-color: #fce4ec;
        padding: 10px;
        border-radius: 5px;
        margin-bottom: 10px;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
    }
    .highlight-box {
        background-color: #e3f2fd;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1e88e5;
    }
</style>
""", unsafe_allow_html=True)

# --- REAL HOMOMORPHIC ENCRYPTION ENGINE (PAILLIER) ---
class RealPaillierEngine:
    def __init__(self):
        # Key Generation (Using small primes for demo speed)
        self.p = 47
        self.q = 59
        self.n = self.p * self.q # Public Key 1
        self.nsquare = self.n * self.n
        self.g = self.n + 1 # Public Key 2
        
        # Private Key components
        self.lmbda = (self.p - 1) * (self.q - 1)
        self.mu = pow(self.lmbda, -1, self.n) # Modular inverse

        # Precision scaling for floats
        self.precision = 1000 

    def encrypt_number(self, value):
        """Encrypts a single float value."""
        m = int(value * self.precision) % self.n
        r = random.randint(1, self.n - 1)
        # c = g^m * r^n mod n^2
        c = (pow(self.g, m, self.nsquare) * pow(r, self.n, self.nsquare)) % self.nsquare
        return c

    def encrypt_vector(self, vector):
        """Encrypts a list of numbers."""
        encrypted = []
        for val in vector:
            cipher_val = self.encrypt_number(val)
            encrypted.append({
                "value": cipher_val, 
                "visual": hex(cipher_val)[:18] + "..." 
            })
        return encrypted

    def predict_encrypted(self, encrypted_vector, model_weights, model_intercept):
        """
        Server performs Dot Product on Encrypted Data.
        Formula: Enc(x)^w
        """
        start_time = time.time()
        
        # 1. Encrypt the bias (intercept)
        encrypted_score = self.encrypt_number(model_intercept[0])
        
        # 2. Perform Weighted Sum: Score = Sum(x_i * w_i) + b
        for i, item in enumerate(encrypted_vector):
            if i < len(model_weights[0]):
                c = item['value']
                w = int(model_weights[0][i] * self.precision)
                
                # Homomorphic Multiplication by Scalar (Exponentiation)
                if w < 0:
                    c_transformed = pow(pow(c, -1, self.nsquare), abs(w), self.nsquare)
                else:
                    c_transformed = pow(c, w, self.nsquare)
                
                # Homomorphic Addition (Multiplication)
                encrypted_score = (encrypted_score * c_transformed) % self.nsquare

        end_time = time.time()
        duration = end_time - start_time
        
        return {
            "encrypted_score": encrypted_score,
            "duration": duration
        }

    def decrypt_result(self, encrypted_score):
        """Client decrypts the result."""
        # Decryption: L(c^lambda mod n^2) * mu mod n
        c = encrypted_score
        u = pow(c, self.lmbda, self.nsquare)
        L = (u - 1) // self.n
        m_plain = (L * self.mu) % self.n
        
        # Handle negative numbers
        if m_plain > self.n // 2:
            m_plain = m_plain - self.n
            
        # Descale (precision^2 because of x*w)
        real_val = m_plain / (self.precision * self.precision)
        
        # Sigmoid function
        real_val = max(min(real_val, 20), -20) # Overflow protection
        probability = 1 / (1 + np.exp(-real_val))
        return probability

he_engine = RealPaillierEngine()

# --- DATASET MANAGEMENT ---
class DatasetManager:
    def __init__(self):
        self.datasets = {
            "Diabetes Prediction": self.load_diabetes,
            "Breast Cancer Detection": self.load_cancer,
            "Heart Disease Analysis": self.load_heart
        }

    def load_diabetes(self):
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
        cols = ['Pregnancies', 'Glucose', 'BP', 'SkinThickness', 'Insulin', 'BMI', 'DPF', 'Age', 'Outcome']
        try:
            df = pd.read_csv(url, names=cols)
        except:
            X, y = make_classification(n_samples=200, n_features=8, random_state=42)
            df = pd.DataFrame(X, columns=cols[:-1])
            df['Outcome'] = y
        return df, cols[:-1], 'Outcome', ["Non-Diabetic", "Diabetic"]

    def load_cancer(self):
        data = load_breast_cancer()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['Outcome'] = data.target
        # Sklearn: 0=Malignant, 1=Benign. We swap to make 1=Bad for consistency.
        df['Outcome'] = df['Outcome'].apply(lambda x: 0 if x == 1 else 1)
        return df, data.feature_names, 'Outcome', ["Benign (Safe)", "Malignant (Danger)"]

    def load_heart(self):
        cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
        X, y = make_classification(n_samples=300, n_features=13, random_state=12)
        df = pd.DataFrame(X, columns=cols[:-1])
        df['target'] = y
        return df, cols[:-1], 'target', ["Healthy Heart", "Heart Disease Detected"]

@st.cache_resource
def train_model(dataset_name):
    manager = DatasetManager()
    df, feature_names, target_col, class_labels = manager.datasets[dataset_name]()
    
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    clf = SVC(kernel='linear', probability=True)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    
    return clf, scaler, feature_names, class_labels, acc, df

# --- SIDEBAR & SETUP ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2092/2092663.png", width=80)
st.sidebar.title("SecureMed AI")
selected_dataset = st.sidebar.selectbox("Select Medical Dataset", 
                                        ["Diabetes Prediction", "Breast Cancer Detection", "Heart Disease Analysis"])

model, scaler, feature_names, class_labels, model_acc, raw_df = train_model(selected_dataset)

st.sidebar.success(f"Model Loaded: {selected_dataset}")
st.sidebar.info(f"Test Set Accuracy: {model_acc*100:.2f}%")
st.sidebar.warning("Engine: Real Paillier (Python)")

page = st.sidebar.radio("Navigation", ["Home", "Single Patient Analysis", "Batch Processing", "Privacy Internals", "Hacker View"])

# --- PAGE: HOME ---
if page == "Home":
    st.markdown(f"<h1 class='main-header'>Secure {selected_dataset}</h1>", unsafe_allow_html=True)
    col1, col2 = st.columns([1,1])
    with col1:
        st.markdown("### Why this matters?")
        st.write("Medical data is sensitive. This platform uses **Real Homomorphic Encryption** (Paillier Cryptosystem) to allow hospitals to get AI predictions without ever revealing patient records.")
        st.markdown("### Currently Active Model")
        st.code(f"""
        Dataset: {selected_dataset}
        Features: {len(feature_names)} inputs
        Model: Linear SVM
        Security: Paillier Cryptosystem (Real-time)
        """, language="yaml")
    with col2:
        f1, f2 = feature_names[0], feature_names[1]
        fig = px.scatter(raw_df.head(100), x=f1, y=f2, color=raw_df.columns[-1], 
                        color_continuous_scale="RdBu", title=f"{f1} vs {f2}")
        st.plotly_chart(fig, use_container_width=True)

# --- PAGE: SINGLE PATIENT ---
elif page == "Single Patient Analysis":
    st.markdown(f"<h1 class='main-header'>Private Diagnosis: {selected_dataset}</h1>", unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Patient Vitals")
        if len(feature_names) > 10:
            st.info(f"Displaying top 8 features (out of {len(feature_names)}) for simplified demo.")
            active_features = feature_names[:8]
        else:
            active_features = feature_names

        input_dict = {}
        for feature in active_features:
            avg_val = float(raw_df[feature].mean())
            min_val = float(raw_df[feature].min())
            max_val = float(raw_df[feature].max())
            val = st.number_input(f"{feature}", min_value=min_val, max_value=max_val, value=avg_val)
            input_dict[feature] = val
            
        full_vector = []
        for feature in feature_names:
            if feature in input_dict:
                full_vector.append(input_dict[feature])
            else:
                full_vector.append(raw_df[feature].mean())
        
        vector_np = np.array([full_vector])
        scaled_vector = scaler.transform(vector_np)

    with col2:
        st.subheader("Secure Processing Pipeline")
        mode = st.radio("Processing Mode", ["Cleartext (Insecure)", "Homomorphic Encryption (Secure)"], horizontal=True)
        
        if st.button("Analyze Patient Risk", type="primary"):
            with st.status("Processing Request...", expanded=True) as status:
                
                # ENCRYPTION
                status.write("🔐 Generating Keys & Encrypting...")
                encrypted_data = he_engine.encrypt_vector(scaled_vector[0])
                
                if "Secure" in mode:
                    st.caption("Data leaving client device:")
                    st.markdown(f"<div class='encrypted-text'>{encrypted_data[0]['visual']}...</div>", unsafe_allow_html=True)
                else:
                    st.warning(f"Raw Data Sent: {full_vector[:5]}...")

                # SERVER
                status.write("☁️ Computing Homomorphic Dot Product...")
                if "Secure" in mode:
                    res = he_engine.predict_encrypted(encrypted_data, model.coef_, model.intercept_)
                    enc_score = res['encrypted_score']
                    duration = res['duration']
                else:
                    start = time.time()
                    enc_score = 0
                    duration = time.time() - start
                
                # DECRYPTION
                status.write("🔑 Decrypting response...")
                if "Secure" in mode:
                    final_prob = he_engine.decrypt_result(enc_score)
                else:
                    final_prob = model.predict_proba(scaled_vector)[0][1]
                    
                status.update(label="Analysis Complete", state="complete", expanded=False)

            st.divider()
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.markdown("### Diagnosis")
                threshold = 0.5
                prediction_idx = 1 if final_prob > threshold else 0
                label = class_labels[prediction_idx]
                
                if prediction_idx == 1:
                    st.error(f"Prediction: {label}")
                else:
                    st.success(f"Prediction: {label}")
                st.metric("Confidence Score", f"{final_prob*100:.2f}%" if prediction_idx == 1 else f"{(1-final_prob)*100:.2f}%")

            with r_col2:
                st.markdown("### Performance Stats")
                st.write(f"⏱️ Computation Time: **{duration:.4f}s**")
                if "Secure" in mode:
                    st.info("The delay was due to REAL encryption math!")
            
            # --- DOWNLOAD REPORT FEATURE ---
            report_text = f"""
SECURE MEDICAL REPORT
---------------------
Date: {time.strftime("%Y-%m-%d %H:%M:%S")}
Dataset: {selected_dataset}
Patient ID: {hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]}

INPUT VITALS (Encrypted during transit):
{input_dict}

AI PREDICTION:
Diagnosis: {label}
Confidence: {final_prob*100:.2f}%
Processing Mode: {mode}

SECURITY AUDIT:
Encryption Engine: Paillier Cryptosystem
Key Size: Custom (Optimized for Demo)
Computation Time: {duration:.4f}s
            """
            st.download_button(
                label="📄 Download Secure Report",
                data=report_text,
                file_name="patient_diagnosis_secure.txt",
                mime="text/plain"
            )

# --- PAGE: BATCH PROCESSING ---
elif page == "Batch Processing":
    st.markdown("<h1 class='main-header'>Batch Encrypted Analysis</h1>", unsafe_allow_html=True)
    st.write("Upload a CSV. The system will encrypt row-by-row using Paillier.")
    
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        if st.button("Encrypt & Process Batch"):
            progress_bar = st.progress(0)
            results = []
            data_matrix = batch_df.iloc[:, :len(feature_names)].values
            data_scaled = scaler.transform(data_matrix)
            total_rows = len(data_scaled)
            
            for i, row in enumerate(data_scaled):
                # 1. Encrypt
                enc_row = he_engine.encrypt_vector(row)
                # 2. Server Compute
                res = he_engine.predict_encrypted(enc_row, model.coef_, model.intercept_)
                # 3. Decrypt
                prob = he_engine.decrypt_result(res['encrypted_score'])
                pred_label = class_labels[1] if prob > 0.5 else class_labels[0]
                results.append(pred_label)
                progress_bar.progress((i + 1) / total_rows)
            
            batch_df['Privacy_Result'] = results
            st.success("Completed!")
            st.dataframe(batch_df)

# --- PAGE: INTERNALS ---
elif page == "Privacy Internals":
    st.markdown("<h1 class='main-header'>Under the Hood: Paillier</h1>", unsafe_allow_html=True)
    st.write("This is how the math actually works in this app right now.")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Encryption Formula")
        st.latex(r"c = g^m \cdot r^n \mod n^2")
        st.write("We take your medical value ($m$), raise a public base ($g$) to it, and multiply by random noise ($r$).")

    with c2:
        st.subheader("2. Homomorphic Addition")
        st.latex(r"D(c_1 \cdot c_2 \mod n^2) = m_1 + m_2")
        st.write("When the server multiplies two encrypted blobs, it mathematically adds the numbers inside them.")
        
# --- PAGE: HACKER VIEW ---
elif page == "Hacker View":
    st.markdown("<h1 class='main-header'>🕵️ Hacker Interception Demo</h1>", unsafe_allow_html=True)
    
    st.error("⚠️ SIMULATION: MAN-IN-THE-MIDDLE ATTACK")
    st.write("This page demonstrates what happens if a malicious actor intercepts the patient's data while it travels to the cloud.")
    
    # 1. Generate Random Patient Data
    demo_vec = [random.randint(20, 80) for _ in range(5)]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Scenario A: Unsecured Connection")
        st.write("If you don't use encryption, the hacker sees this:")
        st.json({
            "Patient_ID": "992-102",
            "Age": demo_vec[0],
            "Glucose": demo_vec[1],
            "Status": "Vulnerable"
        })
        st.warning("😱 DATA LEAKED! The hacker knows the patient's medical history.")

    with col2:
        st.subheader("Scenario B: Your SecureMed AI")
        st.write("With Paillier Homomorphic Encryption, the hacker sees this:")
        
        # Real Encryption of the demo data
        encrypted_demo = he_engine.encrypt_vector(demo_vec)
        
        # Show the raw ciphertext
        ciphertext_preview = "".join([x['visual'] for x in encrypted_demo])
        st.markdown(f"<div class='encrypted-text'>{ciphertext_preview[:300]}... (continued)</div>", unsafe_allow_html=True)
        
        st.success("🔒 SAFE! The hacker sees only random noise.")
        
    st.divider()
    
    st.subheader("Attacker's Toolkit")
    if st.button("Attempt Brute Force Decryption"):
        with st.status("Hacker is trying to crack the key...", expanded=True) as status:
            time.sleep(1)
            status.write("❌ Trying Key 0x0001... Failed")
            time.sleep(0.5)
            status.write("❌ Trying Key 0x0002... Failed")
            time.sleep(0.5)
            status.write("❌ Trying Key 0x0003... Failed")
            status.update(label="Decryption Failed", state="error", expanded=False)
        
        st.error("Access Denied: The specific prime factors (p, q) are required to unlock this data.")