---
layout: post
title:  "Elliptic Curves and Post Quantum Cryptography"
date:   2027-01-10 18:50:11 +0530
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

Before going into elliptic curves, I would like to explain how the RSA algorithm works and how it solves problems related to public key cryptography, digital signatures, message encryption and so on (for people who are not already aware). `Elliptic curves (ECC)` will be built upon as an improvement over RSA where the number of bits required for the private/public keys for same level of "hardness" as RSA is much smaller. A 256-bit ECC key roughly matches a 3072-bit RSA key. We will see what all of these means very soon.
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
How do we convert a string text message M into an integer M modulo n?
<br/><br/>
Convert each character into its corresponding `ASCII` values in the range `[0,255]` and then convert the byte-array into a decimal integer assuming the byte-array is a base-256 representation. For e.g. if the word is "LLM", then the byte-array is `[76, 76, 77]` and the corresponding decimal is `M=76*256^2 + 76*256 + 77=5000269`. Choose n which must be greater than M such as `10007*10009=100160063` else `M (mod n)` will wrap around and we will never be able to recover the original message. 
<br/><br/>
For an eavesdropper, Chris, if they know either p or q, they can recover the original message. But knowing only `n`, recovering `p` and/or `q` is a hard problem to solve. The fastest known classical algorithm is the `GNFS (General Number Field Sieve)` algorithm with sub-exponential complexity. The adversary can determine `p` and/or `q` by also knowing `φ(n)` because they only need to solve a quadratic equation as below:
<br/><br/>
![ecc1](/docs/assets/ecc5.png)
<br/><br/>

