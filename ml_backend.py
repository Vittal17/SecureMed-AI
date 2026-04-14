# ml_backend.py

class CloudSVM:
    """
    Simulates the Cloud Server. 
    Holds multiple SVM models, including weights, thresholds, and performance metrics.
    """
    def __init__(self):
        self.models = {
            "Diabetes Risk": {
                "weights": {'Glucose': 5, 'BMI': 2, 'Age': 1},
                "threshold": 750,
                "accuracy": "94.2%",
                "f1_score": "0.91"
            },
            "Heart Disease Risk": {
                "weights": {'Blood Pressure': 4, 'Cholesterol': 2, 'Heart Rate': 1},
                "threshold": 1150,
                "accuracy": "91.8%",
                "f1_score": "0.89"
            },
            "Breast Cancer Analysis": {
                "weights": {'Tumor Radius': 6, 'Texture': 3, 'Perimeter': 2},
                "threshold": 380,
                "accuracy": "97.5%",
                "f1_score": "0.96"
            },
            "Liver Disease Risk": {
                "weights": {'Bilirubin (Scaled)': 8, 'SGPT Enzyme': 3, 'Age': 1},
                "threshold": 300,
                "accuracy": "88.4%",
                "f1_score": "0.85"
            },
            "Kidney Disease Risk": {
                "weights": {'Blood Urea': 4, 'Serum Creatinine (Scaled)': 7, 'Blood Pressure': 2},
                "threshold": 500,
                "accuracy": "92.1%",
                "f1_score": "0.90"
            }
        }

    def get_model(self, disease_name):
        return self.models[disease_name]

    def calculate_encrypted_score(self, encrypted_data, weights, n_sq):
        """
        PERFORMS BLIND MATH.
        Dynamically applies whatever weights are passed to it.
        """
        encrypted_score = 1 
        
        for feature, cipher in encrypted_data.items():
            weight = weights[feature]
            
            # Homomorphic Scalar Multiplication: E(m)^Weight
            weighted_cipher = pow(cipher, weight, n_sq)
            
            # Homomorphic Addition: E(m1) * E(m2)
            encrypted_score = (encrypted_score * weighted_cipher) % n_sq
            
        return encrypted_score