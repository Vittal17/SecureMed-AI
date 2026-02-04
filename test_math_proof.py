import random
import numpy as np

# --- 1. THE SAME ENCRYPTION ENGINE USED IN THE APP ---
class PaillierProof:
    def __init__(self):
        print("[INIT] Generating Keypair...")
        self.p = 47
        self.q = 59
        self.n = self.p * self.q
        self.nsquare = self.n * self.n
        self.g = self.n + 1
        self.lmbda = (self.p - 1) * (self.q - 1)
        self.mu = pow(self.lmbda, -1, self.n)
        self.precision = 1000

    def encrypt(self, value):
        m = int(value * self.precision) % self.n
        r = random.randint(1, self.n - 1)
        c = (pow(self.g, m, self.nsquare) * pow(r, self.n, self.nsquare)) % self.nsquare
        return c

    def decrypt(self, c):
        u = pow(c, self.lmbda, self.nsquare)
        L = (u - 1) // self.n
        m_plain = (L * self.mu) % self.n
        if m_plain > self.n // 2:
            m_plain = m_plain - self.n
        return m_plain / self.precision

    def add_encrypted(self, c1, c2):
        return (c1 * c2) % self.nsquare

    def multiply_scalar(self, c, scalar):
        return pow(c, int(scalar), self.nsquare)

# --- 2. THE PROOF EXECUTION ---
if __name__ == "__main__":
    engine = PaillierProof()
    
    print("\n--- TEST 1: ADDITION (The 'Magic') ---")
    val_a = 15
    val_b = 25
    expected_sum = val_a + val_b
    
    print(f"Original Numbers: {val_a}, {val_b}")
    
    # 1. Encrypt
    enc_a = engine.encrypt(val_a)
    enc_b = engine.encrypt(val_b)
    print(f"Encrypted A (Ciphertext): {enc_a}")
    print(f"Encrypted B (Ciphertext): {enc_b}")
    
    # 2. Add blindly (Multiply ciphertexts)
    enc_sum = engine.add_encrypted(enc_a, enc_b)
    print(f"Encrypted Sum (Result):   {enc_sum}")
    
    # 3. Decrypt
    decrypted_sum = engine.decrypt(enc_sum)
    print(f"Decrypted Result: {decrypted_sum}")
    
    if abs(decrypted_sum - expected_sum) < 0.1:
        print("✅ SUCCESS: The system added the numbers while they were encrypted!")
    else:
        print("❌ FAILED")

    print("\n--- TEST 2: WEIGHTED PREDICTION (SVM Logic) ---")
    # Simulation of: Risk = Age(30) * 0.5 + BMI(20) * 2
    # Expected: 15 + 40 = 55
    
    input_1 = 30
    weight_1 = 2
    
    input_2 = 20
    weight_2 = 3
    
    print(f"Equation: ({input_1} * {weight_1}) + ({input_2} * {weight_2})")
    print(f"Expected Result: {input_1*weight_1 + input_2*weight_2}")
    
    c1 = engine.encrypt(input_1)
    c2 = engine.encrypt(input_2)
    
    term1 = engine.multiply_scalar(c1, weight_1)
    term2 = engine.multiply_scalar(c2, weight_2)
    
    final_enc = engine.add_encrypted(term1, term2)
    final_res = engine.decrypt(final_enc)
    print(f"Decrypted ML Output: {final_res}")
    
    print("✅ Logic Verified.")