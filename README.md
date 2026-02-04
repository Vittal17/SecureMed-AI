🛡️ SecureMed AI: Privacy-Preserving Disease Prediction

SecureMed AI is a cutting-edge machine learning application designed to demonstrate Privacy-Preserving Machine Learning (PPML) in healthcare. It allows patients to receive AI-driven diagnoses for diseases (Diabetes, Heart Disease, Breast Cancer) without ever revealing their raw medical data to the server.

The system utilizes Homomorphic Encryption (Paillier Cryptosystem) to perform computations on encrypted data. The server processes the patient's data while it remains mathematically locked, ensuring total privacy.

🚀 Key Features

🔒 Real Homomorphic Encryption: Implements the Paillier Cryptosystem from scratch in Python (Key Generation, Encryption, Decryption).

🏥 Multi-Disease Support:

Diabetes Prediction (Pima Indians Dataset)

Breast Cancer Detection (Wisconsin Diagnostic Dataset)

Heart Disease Analysis (UCI Heart Disease Dataset)

📊 Interactive Dashboard: A professional UI built with Streamlit featuring real-time encryption visualization.

📑 Secure Reporting: Generates and downloads encrypted medical reports for patients.

⚡ Batch Processing: Supports CSV uploads for processing multiple patient records simultaneously.

🛡️ Mathematical Proof: Includes a standalone script to verify the homomorphic properties ($Enc(A) + Enc(B)$) without the UI.

🛠️ Technology Stack

Language: Python 3.8+

Frontend/UI: Streamlit

Machine Learning: Scikit-Learn (Support Vector Machines)

Cryptography: Custom Python implementation of Paillier Encryption

Visualization: Plotly & Pandas

📂 Project Structure

SecureMed_Project/
│
├── privacy_app.py        # The MAIN Application (Frontend + Backend + Crypto Engine)
├── requirements.txt      # List of libraries required to run the app
├── test_math_proof.py    # A script to prove the math works (for presentations/viva)
└── README.md             # This documentation file


⚙️ Installation & Setup

Prerequisite: Ensure you have Python installed. You can check by typing python --version in your terminal.

Install Dependencies:
Open your terminal/command prompt in the project folder and run:

pip install -r requirements.txt


▶️ How to Run the App

There are two ways to run the application depending on your system configuration.

Method 1 (Standard):

streamlit run privacy_app.py


Method 2 (If Method 1 fails):
Use this if you see an error saying "'streamlit' is not recognized"

python -m streamlit run privacy_app.py


Once the command runs, your default web browser will open automatically to http://localhost:8501.

🧪 Verifying the Math (For Evaluators)

To prove that the encryption is real and not just a visual effect, run the proof script in your terminal:

python test_math_proof.py


This script runs a test case:

Encrypts two numbers (e.g., 15 and 25).

Adds them together while encrypted.

Decrypts the result to prove it equals 40.

🧮 How It Works (The Math)

The project relies on the Additive Homomorphic Property of the Paillier Cryptosystem:

$$D(E(m_1) \cdot E(m_2) \mod n^2) = m_1 + m_2 \mod n$$

This allows the Linear SVM (Dot Product) to be calculated blindly by the server:


$$Risk Score = \sum (Weight_i \cdot Input_i) + Bias$$

The server computes this as:


$$E(Score) = \prod (E(Input_i)^{Weight_i}) \cdot E(Bias)$$

⚠️ Disclaimer

This project is for educational and academic demonstration purposes. While the cryptographic logic follows the standard Paillier scheme, the key sizes (primes) used are optimized for demonstration speed and user experience rather than military-grade security.
