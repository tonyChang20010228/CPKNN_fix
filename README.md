# Privacy-Preserving Multi-Cloud kNN using CKKS Homomorphic Encryption(CPkNN)

![C++](https://img.shields.io/badge/C++-17-blue.svg) ![OpenFHE](https://img.shields.io/badge/OpenFHE-v1.x-green.svg) ![License](https://img.shields.io/badge/License-MIT-yellow.svg)

This repository implements a **Privacy-Preserving k-Nearest Neighbors (kNN) classification system** in a multi-cloud environment using **CKKS Homomorphic Encryption**. The system allows a client to query distributed encrypted datasets without revealing the query or the data to any single cloud entity.

Key technologies include **Secure Bitonic Sort** for global ranking and a **Parallel Tree ArgMax** for final class voting, optimized for limited hardware resources (RAM & Depth constraints).

## ✨ Key Features

* **Protocol**: Multi-Cloud Architecture (Querist, Coordinator, Data Clouds).
* **Cryptosystem**: CKKS Scheme (via [OpenFHE](https://github.com/openfheorg/openfhe)).
* **Algorithms**:
    * **Secure Distance Computation**: Euclidean distance in encrypted domain.
    * **Secure Comparison**: Polynomial approximation (Chebyshev) with `Tau=0.5`.
    * **Global Sorting**: Encrypted Bitonic Sort Network.
    * **Final Voting**: Parallel Tree ArgMax protocol.
* **Optimization**: Tuned parameters (`RingDim=32768`, `Depth=38`, `Scale=45`) to balance precision and memory usage.

## 🧩 System Architecture

<p align="center">
  <img src="figures/system_arch.png" alt="Multi-Cloud kNN Architecture" width="720">
</p>



## 📂 Project Structure

```text
CKKS-Bitonic-Sort/
├── CMakeLists.txt           # CMake build configuration
├── README.md                # Project documentation
├── .gitignore               # Git ignore rules
│
├── include/                 # Header files
│   ├── CloudEntities.h      # Cloud server logic (kNN, Sort, ArgMax)
│   ├── KeyManager.h         # Key generation & distribution
│   ├── FHE_Params.h         # Parameter definitions
│   └── Querist.h            # Client-side logic
│
├── src/                     # Source code
│   ├── main.cpp             # Main entry: Multi-Cloud System Demo
│   ├── RealDataExp.cpp      # Experiment: Performance Baseline & Payload Measurement
│   ├── CloudEntities.cpp    # Implementation of secure algorithms
│   ├── KeyManager.cpp       # Key management implementation
│   ├── Querist.cpp          # Client implementation
│   └── data/                # Sample datasets (e.g., digits.txt)
│
├── scripts/                 # Python scripts for data plotting
│   ├── plot_results.py
│   └── ...
│
└── figures/                 # Experiment results & Logs
    ├── Performance_Log.csv
    └── ...
```
---

## 🛠️ Prerequisites

Before building the project, ensure you have the following installed:

- **C++ Compiler:** GCC/G++ 9.0 or later (**C++17 required**)
- **CMake:** Version 3.16 or later
- **OpenFHE Library:**
  - This project depends on **OpenFHE**
  - Please download and install **OpenFHE v1.x** locally,  
    **or** place the `openfhe-source` folder in the repository root and update `CMakeLists.txt` accordingly.

---

## 🚀 Build & Installation

### 1) Clone the repository

~~~bash
git clone https://github.com/YourUsername/CPkNN.git
cd CPkNN
~~~

### 2) Create a build directory

~~~bash
mkdir -p build
cd build
~~~

### 3) Compile the project

~~~bash
cmake ..
make
~~~

> Tip (modern CMake one-liner):
>
> ~~~bash
> cmake -S . -B build && cmake --build build -j
> ~~~

---

## 🏃 Usage

### 1) Run the Multi-Cloud kNN System

This executable demonstrates the full workflow:

**Key Gen → Encrypted Query → Cloud Processing → Bitonic Sort → ArgMax → Decryption**

~~~bash
./cp_knn_exec
~~~

**Expected Output:**  
It will print the status of each stage and finally output the decrypted classification result.

---

### 2) Run Real Data Experiments

This executable measures key sizes, payload overhead, and verifies numerical precision using the **Digits dataset**.

~~~bash
./real_data_exp
~~~

**Features:**
- Checks correctness (consistency rate vs plaintext)
- Measures serialized sizes of keys and ciphertexts (MB/GB)
- Logs performance metrics to `figures/Performance_Log.csv`

---

## ⚙️ Configuration

The cryptographic parameters are **hardcoded** in `src/main.cpp` and `src/RealDataExp.cpp` to ensure stability on standard hardware (**32GB RAM**).

**Current Stable Settings:**
- **Ring Dimension:** 32,768
- **Multiplicative Depth:** 38
- **Scaling Mod Size:** 45 bits
- **Comparison Param (Tau):** 0.5
- **Iterations:** 2

To adjust these parameters, modify the `FHEParams` struct in the source files.

---

## 📊 Results

Generated logs and performance comparisons can be found in the `figures/` directory.  
Use the scripts in `scripts/` to visualize the data:

~~~bash
python3 scripts/plot_results.py
~~~


