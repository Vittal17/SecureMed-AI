# 🛡️ SecureMed AI: Privacy-Preserving Disease Prediction

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B.svg)
![Security](https://img.shields.io/badge/Security-Homomorphic_Encryption-brightgreen.svg)

**SecureMed AI** is a privacy-preserving machine learning application that predicts disease risks without ever exposing raw patient data. By bridging the **Paillier Cryptosystem** with **Support Vector Machine (SVM)** models, this project demonstrates real-time Zero-Knowledge Machine Learning in healthcare.

---

## 🚀 The Problem & Our Solution
In traditional healthcare AI, patient data must be sent to centralized cloud servers for analysis, creating massive vulnerabilities for data breaches and medical identity theft. 

**SecureMed AI solves this using Homomorphic Encryption.** 1. The patient's device encrypts the medical vitals locally.
2. The cloud server performs complex AI mathematical calculations (Scalar Multiplication & Homomorphic Addition) directly on the *locked* ciphertext.
3. The server returns an encrypted diagnosis, ensuring it **never sees the patient's raw data.**

---

## ✨ Key Features
* 🔒 **Zero-Knowledge Inference:** The server acts as a "blind calculator," executing the AI model without decrypting the inputs.
* 🏥 **Multi-Disease Architecture:** Dynamically routes data to specialized models for Diabetes, Heart Disease, Breast Cancer, Liver Disease, and Kidney Disease.
* 🎓 **Educational Dashboard:** Features a "Glass Box" UI that visualizes the real-time cryptographic math (Ciphertext exponentiation and multiplication) to prove data security.
* 📊 **Clinical Validation:** Displays model accuracy, F1-Scores, and feature contribution breakdowns.
* 📄 **Secure Reporting:** Generates downloadable, text-based diagnostic reports for patient records.

---

## 🏗️ System Architecture
The codebase is decoupled into three distinct pillars to separate the UI, the Cryptography, and the AI logic:

* `app.py`: The Streamlit frontend. Handles user inputs, local encryption, and decryption of the final result.
* `crypto_engine.py`: A custom, educational implementation of the Paillier Cryptosystem (Key Generation, Encryption, and Decryption math).
* `ml_backend.py`: The Cloud Server simulation. It holds the pre-trained Linear SVM weights and performs homomorphic exponentiation and multiplication to generate the risk score.

---

## ⚙️ How to Run Locally

**1. Clone the repository:**
```bash
git clone [https://github.com/Vittal17/SecureMed-AI.git](https://github.com/Vittal17/SecureMed-AI.git)
cd SecureMed-AI
