# CP-kNN: privacy-preserving k-NN classification across multiple clouds (research prototype)

CKKS homomorphic encryption + proxy re-encryption (PRE) with OpenFHE. This is a prototype for experiments, **not
production code**. Read [Status](#status) before using any number from it.

<p align="center"><img src="figures/system_arch.png" alt="CP-kNN roles and message flow" width="640"></p>

The repository has two independent implementations:

| Directory | Language | What it covers |
|---|---|---|
| [`simd_topk/`](simd_topk/) | Python (OpenFHE bindings) | **Current local filter** (SIMD Bitonic top-K) and the full flow for 2 clouds: encrypted distance, filter, PRE, coordinator sort, vote, ArgMax |
| `src/`, `include/`, `exp/` | C++ | Protocol roles (KeyManager, DataCloud, Coordinator, Querist), PRE, encrypted score, Bitonic sort, one-hot ArgMax, earlier filter prototypes |

## Status

| Component | `simd_topk/` | C++ `src/` |
|---|---|---|
| Encrypted distance | implemented | implemented |
| Local filter | implemented: SIMD Bitonic top-K | **placeholder**: returns the first `K_out` records regardless of distance |
| PRE (cloud → coordinator → querist) | implemented | implemented |
| Coordinator sort, vote, ArgMax | implemented | implemented, small inputs only |
| 128-bit parameters | **single-cloud distance + filter only** | no (`HEStd_NotSet`) |

Measured on UCI digits (1297 records, 64 features, 10 classes):

| Experiment | Security | Result |
|---|---|---|
| One cloud, distance + filter, `K_out` = 8 | 128-bit | 5/5 queries correct |
| One cloud, distance + filter, `K_out` = 16 | 128-bit | 1/1 query correct |
| One cloud, distance + filter, `K_out` = 32 | 128-bit | 1/1 query correct |
| 2 clouds, full flow, queries 0–9 | **not 128-bit** | 10/10 labels equal plaintext k-NN |
| 2 clouds, full flow, the 11 queries decided by one vote | **not 128-bit** | 11/11 labels equal plaintext k-NN |
| C++ end to end, 2 clouds with 2 records each | **not 128-bit** | 6/6 labels equal plaintext k-NN |

Timings, memory, communication and failed configurations are in [`simd_topk/README.md`](simd_topk/README.md).

### Limitations

- The 128-bit results cover 7 query runs (5 different queries) on one data set and one cloud. They do not establish a general accuracy.
- The full multi-cloud flow has not been run with 128-bit parameters.
- PRE uses OpenFHE's `INDCPA` mode, the only one it supports for CKKS. HRA security is not provided, and no noise
  flooding is applied to decrypted results.
- The programs hold all secret keys in one process so that results can be checked. Decrypted values are not fed back
  into the computation.
- This code does not reproduce the performance figures of the earlier manuscript.

## Python: `simd_topk/`

Linux or WSL. Used with Python 3.12 and `openfhe` 1.6.1 on Ubuntu 24.04.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install openfhe numpy scikit-learn
cd simd_topk
python3 simd_topk.py plain --kout 8 16 32      # plaintext check, no encryption, about 1 min
```

See [`simd_topk/README.md`](simd_topk/README.md) for the encrypted runs.

## C++

Tested with OpenFHE 1.4.2 on Ubuntu 24.04.

```bash
git clone --branch v1.4.2 https://github.com/openfheorg/openfhe-development.git
cmake -S openfhe-development -B openfhe-development/build -DBUILD_EXAMPLES=OFF -DBUILD_UNITTESTS=OFF -DBUILD_BENCHMARKS=OFF
cmake --build openfhe-development/build -j
sudo cmake --install openfhe-development/build
bash scripts/build.sh            # or: bash scripts/build.sh <OpenFHE install prefix>
```

| Script | What it runs | Parameters (ring / scale / depth) |
|---|---|---|
| `scripts/run_checks.sh` | 100 re-encryption round trips, score error, unit costs | 16384 / 50 / 21 |
| `scripts/run_e2e_small.sh` | smallest end-to-end run on digits, 6 queries | 32768 / 45 / 52 |
| `scripts/run_filter.sh` | earlier pivot-based filter prototype, n=16 and 32 | 16384 / 50 / 55 |
| `scripts/run_sim.sh` | **plaintext** filter simulation on digits, MNIST, Covertype | – |

`build/cpknn_demo` runs one query on four hand-written records and checks the result against plaintext k-NN
(about 1 min, 6 GB RAM; exit code 1 on mismatch). Script output goes to `build/out/`; reference outputs are in `results/`.

| Quantity (16 threads, 31 GB RAM) | Value |
|---|---|
| Re-encryption round trip, 100 trials (ring 16384, depth 21) | 0 failures, max error 8.6e-12 |
| Score error, 100 pairs | mean about 3e-11, max about 1e-10 (varies between runs) |
| End to end, per query (small run above) | about 39 s (33 s in the coordinator) |
| Pivot-based filter prototype, n=16 / n=32 | 2/2 and **1/2** queries correct |

Notes:

- Key switching must be `HYBRID`: with `BV`, CKKS proxy re-encryption fails to decrypt. Do not pass the destination
  public key to `ReEncrypt`.
- The caller must set a public score range (`FHEParams::score_lo`, `score_hi`). Scores outside it give wrong results
  without an error.
- Records and queries are repeated with period 1024 over the slots (see `Tile` in `src/main.cpp`).
