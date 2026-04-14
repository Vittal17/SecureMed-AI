# crypto_engine.py
import random
import math

class SecurePaillier:
    """
    A clean, educational implementation of the Paillier Cryptosystem.
    Used to demonstrate Homomorphic Encryption to the panel.
    """
    def __init__(self, p=47, q=59):
        # 1. Key Generation (using small primes for fast demo performance)
        self.p = p
        self.q = q
        self.n = p * q
        self.n_sq = self.n ** 2
        self.g = self.n + 1
        
        # Private Key components
        self.lmbda = math.lcm(p - 1, q - 1)
        self.mu = self._mod_inverse(self._L(pow(self.g, self.lmbda, self.n_sq)), self.n)

    def _L(self, x):
        return (x - 1) // self.n

    def _mod_inverse(self, a, m):
        return pow(a, -1, m)

    def encrypt(self, m):
        """
        Locks the medical data.
        Formula: c = (g^m * r^n) mod n^2
        """
        r = random.randint(1, self.n - 1)
        c = (pow(self.g, m, self.n_sq) * pow(r, self.n, self.n_sq)) % self.n_sq
        return c

    def decrypt(self, c):
        """
        Unlocks the result using the Private Key.
        Formula: m = L(c^lambda mod n^2) * mu mod n
        """
        u = pow(c, self.lmbda, self.n_sq)
        m = (self._L(u) * self.mu) % self.n
        return m

    def get_public_key(self):
        return (self.n, self.g, self.n_sq)