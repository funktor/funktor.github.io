---
layout: post
title:  "Elliptic Curves and Post Quantum Cryptography"
date:   2027-01-15 18:50:11 +0530
categories: math
---
Recently there has been a lot of buzz around AI on the verge of cracking internet scale encryption algorithms which includes the likes of `RSA`, `Elliptic Curves` and even some post-quantum algorithms. But according to some cryptography experts, most of the advancement has been theoretical so far. In this post, I would diverge from the traditional ML algorithms into number theoretic maths and quantum computing for cryptography and explain the maths behind the sophisticated algorithms that powers the global security protocols and show how AI advancements pose a threat. To be more specific, we are going to deep dive into elliptic curve cryptography and post-quantum algorithms.
<br/><br/>
Motivation :  Here are some well known applications that heavily rely on cryptographic algorithms:
1. HTTPS/TLS and SSH.
2. Encrypting chat messages.
3. Digital banking, online payments etc.
4. Bitcoin and other cryptocurrencies.
5. VPNs.
<br/><br/>

Before going into elliptic curves, I would like to briefly touch upon how the RSA algorithm works and how it solves problems related to public key cryptography (for people who are not already aware). `Elliptic curves (ECC)` will be built upon as an improvement over RSA where the number of bits required for the private/public keys for the same level of "hardness" as RSA is much smaller. A 256-bit ECC key roughly matches a 3072-bit RSA key. We will see what all of these means very soon.
<br/><br/>
How does RSA public/private key algorithm work?
<br/><br/>
```
1. Choose two distinct, large prime numbers, p and q.

2. Compute the modulus (n). Multiply the primes together: n = p × q. 
   Value of n is public.
   
3. Compute Euler's totient function (φ(n)). Calculate φ(n) = (p - 1)(q - 1).

4. Pick an integer e such that 1 < e < φ(n) s.t. e shares no common factors with φ(n) (i.e. gcd(e, φ(n)) = 1). 
   e is the public key.
   
5. Find d as the modular multiplicative inverse of e mod φ(n), i.e. d*e = 1 mod (φ(n)). 
   d is the private key.
```
<br/><br/>
Suppose Alice wants to send Bob a message `M (mod n)` over chat. The chat server encrypts the message M to `M_enc` using Bob's public key `e` before sending it over the internet. Bob decrypts the encrypted text as `M_dec` using his private key `d` as follows:
<br/><br/>
![ecc1](/docs/assets/ecc2.png)
<br/><br/>
The property that M raised to the power of `φ(n) (mod n)` is 1 can be proven by noting that multiplying a prime factor of `a` by `a` itself `modulo n` gives a quantity that is the product of a with another prime factor of `a` i.e.
<br/><br/>
![ecc1](/docs/assets/ecc4.png)
<br/><br/>
How do we convert a string text message M into an integer `M modulo n`?
<br/><br/>
Convert each character into its corresponding `ASCII` values in the range `[0,255]` and then convert the byte-array into a decimal integer assuming the byte-array is a base-256 representation. For e.g. if the word is "LLM", then the byte-array is `[76, 76, 77]` and the corresponding decimal is `M=76*256^2 + 76*256 + 77=5000269`. Choose n which must be greater than M such as `10007*10009=100160063` else `M (mod n)` will wrap around and we will never be able to recover the original message. 
<br/><br/>
For an eavesdropper, Chris, if they know either p or q, they can recover the original message. But knowing only `n`, recovering `p` and/or `q` is a hard problem to solve. The fastest known classical algorithm is the `GNFS (General Number Field Sieve)` algorithm with sub-exponential complexity. The adversary can determine `p` and/or `q` by also knowing `φ(n)` because they only need to solve a quadratic equation as below:
<br/><br/>
![ecc1](/docs/assets/ecc5.png)
<br/><br/>
Here is prototype RSA encryption/decryption implementation in Python. Note that this is just a simpler version of the actual production grade RSA implementation.
<br/><br/>
```python
import random

def sieve(n):
    """
    Generate prime numbers upto including n using Sieve of Eratosthenes approach.
    Time complexity = O(nloglogn).
    """
    assert n >= 2, "sieve(n): n should be >= 2"
    prev = {}
    next = {}
    for i in range(2, n+1):
        prev[i] = i-1 if i > 2 else None
        next[i] = i+1 if i < n else None

    head = 2
    primes = []

    while head is not None:
        primes += [head]
        for h in range(2*head, n+1, head):
            if h in prev and h in next:
                x = prev[h]
                y = next[h]
                next[x] = y
                prev[y] = x
                prev.pop(h)
                next.pop(h)

        head = next[head]

    return primes

def exponent_mod(b, m, n):
    """
    Computes b^m (mod n) using divide and conquer.
    Time complexity (bit operations) = O(logm(logn)^2)
    """
    if m == 0:
        return 1
    else:
        if m % 2 == 0:
            a = exponent_mod(b, m >> 1, n)
            return ((a % n) * (a % n)) % n
        else:
            a = exponent_mod(b, (m-1) >> 1, n)
            return (b*(((a % n) * (a % n)) % n)) % n

def rabin_miller_test(p, k):
    """
    Rabin-Miller primality test for p.
    """
    # Fermat's Little Theorem test for rejecting obvious composites
    if exponent_mod(2, p-1, p) != 1:
        return False

    d = p-1
    s = 0
    while d > 0:
        if d % 2 == 0:
            d = d // 2
            s += 1
        else:
            break

    k = min(k, p-3)
    a = random.sample(range(2, p-1), k)

    for i in range(k):
        x = exponent_mod(a[i], d, p)
        if x != 1 and x != p-1:
            for _ in range(s-1):
                x = (x*x) % p
                if x == p-1:
                    break
                if x == 1:
                    return False

    return True


def generate_prime(nbits:int, ntrials:int=100, e:int=1):
    """
    Generate a prime number of 'nbits' number of bits.
    """

    small_primes = sieve(5000)
    a = (1 << (nbits-1))+1
    b = (1 << (nbits))-1
    ntrials = min(ntrials, b-a+1)
    p = random.sample(range(a, b+1), ntrials)
    pe = []

    # Exclude the candidates for which (p[i]-1) % e == 0
    for i in range(ntrials):
        if (p[i]-1) % e != 0:
            pe += [p[i]]

    for i in range(len(pe)):
        flag = True
        for q in small_primes:
            if q >= pe[i]:
                break

            if pe[i] % q == 0:
                flag = False
                break

        if flag:
            flag = rabin_miller_test(pe[i], 10)

        if flag:
            return pe[i]


def get_int_encoded(s:str):
    """
    Encode string to integer.
    """
    h = 0
    s = list(s)
    m = 1
    for i in range(len(s)-1, -1, -1):
        h += ord(s[i])*m
        m *= 256
    return h


def get_str_decoded(h:int):
    """
    Decode integer to string.
    """
    out = ""
    while h > 0:
        s = h & ((1 << 8) - 1)
        h = h >> 8
        out = chr(s) + out

    return out


def get_inverse(e, n):
    """
    Multiplicative inverse of e mod n.
    """
    t, new_t = 0, 1
    r, new_r = n, e

    while new_r != 0:
        quotient = r // new_r
        t, new_t = new_t, t - quotient * new_t
        r, new_r = new_r, r - quotient * new_r

    if r > 1:
        raise ValueError("e is not invertible (gcd != 1)")
    if t < 0:
        t += n

    return t

class RSA:
    prime_num_bits = 50
    pub = 65537
    prv = None
    n = None
    block_size = None

    @staticmethod
    def init(nbits):
        RSA.prime_num_bits = nbits
        p = generate_prime(RSA.prime_num_bits, e=RSA.pub)
        q = generate_prime(RSA.prime_num_bits, e=RSA.pub)
        RSA.n = p*q
        phi_n = (p-1)*(q-1)
        RSA.prv = get_inverse(RSA.pub, phi_n)
        RSA.block_size = (2 * RSA.prime_num_bits) // 8

    @staticmethod
    def encrypt(msg:str):
        res = []
        for i in range(0, len(msg), RSA.block_size):
            s = msg[i:min(i+RSA.block_size, len(msg))]
            h = get_int_encoded(s)
            g = exponent_mod(h, RSA.pub, RSA.n)
            res += [g]

        return res

    @staticmethod
    def decrypt(enc_msg:list[int]):
        out = ""
        for i in range(len(enc_msg)):
            dec = get_str_decoded(exponent_mod(enc_msg[i], RSA.prv, RSA.n))
            out += dec

        return out
```
<br/><br/>
Testing the RSA implementation as follows:
<br/><br/>
```python
RSA.init(50)

msg = """Elliptic curve cryptography (ECC) is a relatively newer form ofpublic key cryptography that provides more security per bit thanother forms of cryptography still being used today. We explorethe mathematical structure and operations of elliptic curves andhow those properties make curves suitable tools forcryptography. A brief historical context is given followed by thesafety of usage in production, as not all curves are free fromvulnerabilities. Next, we compare ECC with other popular formsof cryptography for both key exchange and digital signatures, interms of security and speed. Traditional applications of ECC,both theoretical and in-practice, are presented, including keyexchange for web browser usage and DNSSEC. We examinemultiple uses of ECC in a mobile context, including cellularphones and the Internet of Things. Modern applications ofcurves are explored, such as iris recognition, RFID, smart grid, aswell as an application for E-health. Finally, we discuss how ECCstacks up in a post-quantum cryptography world. """

enc = RSA.encrypt(msg)
dec = RSA.decrypt(enc)
assert dec == msg, "Incorrect decryption!!!"
```
<br/><br/>
Note the number of helper methods used in the above implementation. In most cryptographic algorithms, we have a lot of similar helper methods for various computational number theoretic applications. The RSA encryption is computed over blocks of messages because the number of bits to encode the full message might far exceed the number of bits in the modulus. Not saying this is the best method but it is one of the methods. Also, the public key `e` is a pre-chosen prime `65537`, which allows us to select the primes `p` and `q` such that the neither `p-1` nor `q-1` is divisible by `e`. We conclude our discussion on RSA here.
<br/><br/>
In elliptic curve cryptography, we define an elliptic curve over a prime field `p` as follows:
<br/><br/>
![ecc1](/docs/assets/ecc7.png)
<br/><br/>
Next, we generate a base point `P=(x,y)` over this curve. Assuming Alice and Bob are the two legitimate participants in the key exchange, Alice generates a secret multiplier `K(A)` and computes her public key `Q(A)=K(A).P` and similarly, Bob generates his secret key `K(B)` and computes his public key `Q(B)=K(B).P`. Once Q(A) and Q(B) are computed, both Alice and Bob computes a shared secret `Q=K(A).Q(B)=K(B).Q(A)`. 
<br/><br/>
<br/><br/>
![ecc1](/docs/assets/ecc15.png)
<br/><br/>
All further encryption and decryption happens through these keys. But before implementing encryption/decryption for our earlier chat example, let's try to understand the maths behind these.
<br/><br/>
Multiplying a point P on an elliptic curve with some constant k, is not simply the product of the x and y coordinates with k respectively. Elliptic curves follow a 3-point rule i.e. given 2 distinct points P and Q on the curve, adding P+Q=R implies that a secant line passing through both P and Q will also intersect a 3rd point R on the curve since the curve is a cubic. Lower order curves do not have this property and higher orders are computationally expensive and thus elliptic curves are preferred.
<br/><br/>
![ecc1](/docs/assets/ecc14.png)
<br/><br/>
But the points P and Q may not always be distinct, for e.g. if the multiplier k=2, then we add P+P instead of P+Q. The line is now a tangent to the curve instead of secant line. The tangent line intersects the curve at one another point which is not the tangent. The slope of the line can be determined by taking the derivative as follows:
<br/><br/>
![ecc1](/docs/assets/ecc12.png)
<br/><br/>
To perform the multiplication `kP` for a constant `k > 1`, a double-and-add rule is followed. For e.g. if k=13, then we first find `2P=P+P`, then `4P=2P+2P`, then `8P=4P+4P`, then `12P=8P+4P`, then `13P=12P+P` or we perform `log(k)` point additions to arrive at the final result. In an alternative approach, k is represented as a binary for e.g. for k=13, we have `1101`. For each bit position i, we calculate `P(i)=2P(i-1)` and then add up `(((u(0)*P(0)+u(1)*P(1))+u(2)*P(2))+u(3)*P(3))` where u(i) is the bit value at position i.
<br/><br/>
```
Starting from LSB:
i=0: u(0)=1, P(0)=P, S=P(0)*u(0)=P(0)=P
i=1: u(1)=0, P(1)=2P=P+P, S=S+P(1)*u(1)=S=P(0)=P
i=2: u(2)=1, P(2)=4P=2P+2P, S=S+P(2)*u(2)=P(0)+P(2)=P+4P=5P
i=3: u(3)=1, P(3)=8P=4P+4P, S=S+P(3)*u(3)=5P+8P=13P
```
<br/><br/>
But note that for the two addition scenarios (`P+P` and `P+Q`), there are certain edge cases such as for `P+Q`, there could be situation where `x(P)=x(Q)` in which case, the slope becomes infinity (`y(P) != y(Q)`) and the secant line then cuts the 3rd point at infinity. Similarly, for `P+P`, if the y-coordinate is 0, the slope goes to infinity. Also, note that not all (x, y) pairs are valid because we need x and y to be integers and the elliptic curve equation implies that we must choose x s.t. `x^3+ax+b (mod p)` is a perfect square modulus p. For e.g. if p=17, a=2, b=2 and x=0, then `x^3+2x+2=2 (mod 17)`. Although 2 is not a perfect square, but if we choose y=6, then `y^2 (mod 17)=2`. Similarly, if x=1, then `x^3+2x+2=5 (mod 17)`, but it is not possible to find any integer y s.t. `y^2 (mod 17)=5`.
<br/><br/>
Implementing the above elliptic curve schemes as follows in Python:
```python
def check_quadratic_residue(x, p):
    """
    Check if there exists solution for y: y^2=x (mod p)
    """
    return exponent_mod(x, (p-1) >> 1, p) == 1

def get_quadratic_residue(x, p):
    """
    Return valid solutions for y: y^2=x (mod p)
    """
    if p % 4 == 3:
        d = exponent_mod(x, (p+1) >> 2, p)
        return (d, p-d)
    else:
        # Tonelli-Shanks algorithm
        q = p-1
        s = 0
        while q > 0:
            if q % 2 == 0:
                q = q >> 1
                s += 1
            else:
                break

        for z in range(2, p):
            if exponent_mod(z, (p-1) >> 1, p) == p-1:
                break

        m = s
        c = exponent_mod(z, q, p)
        t = exponent_mod(x, q, p)
        r = exponent_mod(x, (q+1) >> 1, p)

        while True:
            if t == 0:
                return (0, p)
            if t == 1:
                return (r, p-r)

            h = exponent_mod(t, 2, p)
            for i in range(1, m):
                if h == 1:
                    break
                h = exponent_mod(h, 2, p)

            b = exponent_mod(c, 1 << (m-i-1), p)
            m = i
            c = exponent_mod(b, 2, p)
            t = t*c % p
            r = r*b % p

class Curve:
    a = 1
    b = 4
    p = 23

    @staticmethod
    def init(a, b, p):
        Curve.a = a
        Curve.b = b
        Curve.p = p

    @staticmethod
    def eval(x):
        return (x**3 + Curve.a*x + Curve.b) % Curve.p

    @staticmethod
    def grad(x):
        return (3*x**2 + Curve.a) % Curve.p

    @staticmethod
    def double(u):
        """
        Compute 2u (mod p).
        """
        if u[1] == 0:
            return None

        m = (Curve.grad(u[0])*get_inverse(2*u[1] % Curve.p, Curve.p)) % Curve.p
        x = (m*m - 2*u[0]) % Curve.p
        y = (m*(x-u[0])+u[1]) % Curve.p
        if x == Curve.p or y == 0:
            return None

        return (x, Curve.p-y)

    @staticmethod
    def add(u, v):
        """
        Add points u and v on the curve. (u + v) (mod p)
        """
        if u[0] == v[0]:
            if u[1] == v[1]:
                return Curve.double(u)
            else:
                return None

        m = (((v[1]-u[1]) % Curve.p)*get_inverse((v[0]-u[0]) % Curve.p, Curve.p)) % Curve.p
        x = (m*m - (u[0] + v[0])) % Curve.p
        y = (m*(x-u[0])+u[1]) % Curve.p
        if x == Curve.p or y == 0:
            return None

        return (x, Curve.p-y)

    @staticmethod
    def mul(k, u):
        """
        Compute ku (mod p).
        """
        b = bin(k)[2:]
        q = u
        s = u
        for i in range(len(b)-2, -1, -1):
            q = Curve.double(q)
            if q is None:
                return None

            if b[i] == '1':
                s = Curve.add(s, q)

            if s is None:
                return None

        return s

    @staticmethod
    def get_pairs():
        """
        Get all valid (x, y) pairs on the curve.
        """
        pairs = []
        for x in range(Curve.p):
            y_2 = Curve.eval(x)
            if check_quadratic_residue(y_2, Curve.p):
                y1, y2 = get_quadratic_residue(y_2, Curve.p)
                pairs += [(x, y1)]
                pairs += [(x, y2)]

        return pairs

    @staticmethod
    def get_order(u):
        """
        For a point u return the group order i.e maximum k s.t. ku (mod p) is a valid point on the curve.
        """
        q = u
        k = 0
        while q is not None:
            k += 1
            q = Curve.add(q, u)
            
        return k
```
<br/><br/>

TODO
```
1. Plot elliptic curve. 
2. RSA GNFS algorithm and time and space complexity.
3. Time and space complexity of key generation, encryption/decryption etc.
4. Discrete log problem and hardness of ECC compared to RSA.
5. Attacks on ECC and AI based attacks on ECC.
6. How to choose the curve and different conditions.
7. How to choose prime.
8. Industry scale curves and hardness of attacks.
9. Number theoretic algorithms explanations - mod inverse, tonelli-shanks quadratic residue etc.
10. AI and ML based attacks.
11. Chat based message encryption/decryption using ECC and simulating attacks.
12. Quantum algorithms and Post Quantum...
```
