# CP-kNN: privacy-preserving k-NN classification across multiple clouds (research prototype)

CKKS homomorphic encryption + proxy re-encryption (PRE) with OpenFHE. This is a prototype for experiments, **not
production code**. Read [Status](#status) before using any number from it.

<p align="center"><img src="figures/system_arch.png" alt="CP-kNN roles and message flow" width="640"></p>

The repository has two independent implementations:

| Directory | Language | What it covers |
|---|---|---|
| [`simd_topk/`](simd_topk/) | Python (OpenFHE bindings) | **Current local filter** (SIMD Bitonic top-K) and the full flow for several clouds: encrypted distance, filter, PRE, coordinator sort, vote, ArgMax |
| `src/`, `include/`, `exp/` | C++ | The same protocol as roles (KeyManager, DataCloud, Coordinator, Querist) with the same filter, plus earlier filter prototypes |

## Status

| Component | `simd_topk/` | C++ `src/` |
|---|---|---|
| Encrypted distance | implemented | implemented |
| Local filter | SIMD Bitonic top-K | SIMD Bitonic top-K (`performSimdFilter`); the older `performLocalkNN` is still a **placeholder** that returns the first `K_out` records regardless of distance |
| PRE (cloud → coordinator → querist) | implemented | implemented |
| Coordinator selection, vote, ArgMax | implemented | implemented |
| Query packed into one ciphertext per cloud, coordinator that merges instead of sorting | `multicloud_split_data.py --packed-query --merge` | always on |
| 128-bit parameters | single-cloud distance + filter; full flow in four settings, **one query each** | selectable, but **no full 128-bit run has been done** |

The SIMD Bitonic top-K filter is a proposed replacement for the ObliviousFilter of the earlier manuscript, not a final
design.

Encrypted runs on UCI digits (1297 records, 64 features, 10 classes):

| Experiment | Security | Result |
|---|---|---|
| One cloud, distance + filter, `K_out` = 8 | 128-bit | 10/10 queries correct |
| One cloud, distance + filter, `K_out` = 16 | 128-bit | 1/1 query correct |
| One cloud, distance + filter, `K_out` = 32 | 128-bit | 1/1 query correct |
| 2 clouds, full flow, query 0 | 128-bit | 1/1 label equals plaintext k-NN |
| 2 clouds, full flow, queries 0–9 | **not 128-bit** | 10/10 labels equal plaintext k-NN |
| 2 clouds, full flow, the 11 queries decided by one vote | **not 128-bit** | 11/11 labels equal plaintext k-NN |
| 2 clouds, full flow, 13 queries with a first-place tie for some k, each voted with k = 2–8 | **not 128-bit** | 91/91 labels equal plaintext k-NN, 24 of them exact ties |
| C++ with the SIMD filter, 2 clouds, full flow, query 0 | **not 128-bit** | 1/1 label equals plaintext k-NN |
| C++ with the placeholder filter, 2 clouds with 2 records each | **not 128-bit** | 6/6 labels equal plaintext k-NN |

Encrypted runs on UCI Letter Recognition (16000 records, 16 features, 26 classes, split over 5 or 2 clouds):

| Experiment | Security | Result |
|---|---|---|
| One of the 5 clouds, distance + filter, `K_out` = 8, query 0 | 128-bit | 1/1 query correct |
| One of the 5 clouds, distance + filter, `K_out` = 8, queries 0–2 | **not 128-bit** | 3/3 queries correct |
| 5 clouds, full flow, query 0 | **not 128-bit** | 1/1 label equals plaintext k-NN |
| 5 clouds, full flow, query 0 | 128-bit | 1/1 label equals plaintext k-NN, after the coordinator failed once and was fixed and re-run |
| 2 clouds with 8000 records each, full flow, query 0 | 128-bit | 1/1 label equals plaintext k-NN |

Encrypted runs on UCI ISOLET (6238 records, 617 features rounded to 0–3, 26 classes, split over 2 clouds):

| Experiment | Security | Result |
|---|---|---|
| One of the 2 clouds, distance + filter, `K_out` = 8, query 0 | 128-bit | 1/1 query correct |
| One of the 2 clouds, distance + filter, `K_out` = 8, queries 0–2 | **not 128-bit** | 3/3 queries correct |
| 2 clouds, full flow, query 0 | 128-bit and **not 128-bit** | 1/1 label equals plaintext k-NN each |

Timings, memory, communication and failed configurations are in [`simd_topk/README.md`](simd_topk/README.md).

### Limitations

- The 128-bit results cover few queries: 12 single-cloud runs on digits (10 different queries), 1 single-cloud run each on
  Letter and ISOLET, and the full flow in four settings (digits 2 clouds, ISOLET 2 clouds, Letter 5 and 2 clouds), always
  with query 0. They do not establish a general accuracy.
- The full flow of all four settings was run once before and once after the changes `--packed-query --merge`, each time with
  the same query.
- At 128-bit one party needs 33–48 GB of RAM + swap, more than the 32 GB of the test machine.
- The C++ program has been tested encrypted with the SIMD filter only on one small example and one digits query.
- All parties run one after another on one machine; transfers are files or memory, without network delay.
- PRE uses OpenFHE's `INDCPA` mode, the only one it supports for CKKS. HRA security is not provided, and no noise
  flooding is applied to decrypted results.
- Secret keys are available to the programs so that results can be checked: in one process, or for
  `multicloud_split.py` as files in its `--dir`, from which each party also derives its own evaluation keys. Decrypted
  values are not fed back into the computation.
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

`build/cpknn_demo` runs one query on 3 clouds with 9 random records each, using the SIMD Bitonic top-K filter, and checks the
result against plaintext k-NN (ring 4096, **not 128-bit secure**; about 5 min, 1.2 GB RAM; exit code 1 on mismatch).

`build/simd_e2e` runs the same protocol on a real data set and checks every layer:

```bash
python3 exp/export_simd_case.py digits 2 500 build/digits2       # needs numpy and scikit-learn
build/simd_e2e build/digits2 --plain                             # plaintext check of the network and the vote
build/simd_e2e build/digits2 --queries 0 --out build/digits2.csv # encrypted, NOT 128-bit secure, about 22 min
```

`--secure` selects 128-bit parameters; this has not been run to the end. Script output goes to `build/out/`; reference
outputs are in `results/` (`simd_cpp_*` for the two programs above).

| Quantity (16 threads, 31 GB RAM) | Value |
|---|---|
| Re-encryption round trip, 100 trials (ring 16384, depth 21) | 0 failures, max error 8.6e-12 |
| Score error, 100 pairs | mean about 3e-11, max about 1e-10 (varies between runs) |
| End to end, per query (`run_e2e_small.sh`, placeholder filter) | about 39 s (33 s in the coordinator) |
| Pivot-based filter prototype, n=16 / n=32 | 2/2 and **1/2** queries correct |

Notes:

- Key switching must be `HYBRID`: with `BV`, CKKS proxy re-encryption fails to decrypt. Do not pass the destination
  public key to `ReEncrypt`.
- SIMD filter: call `FHEParams::useSimdTopK` with integer features and a public bound on the squared distance. Distances
  above the bound give wrong results without an error.
- Older path (`performLocalkNN`, `aggregateAndVote`): the caller must set a public score range (`FHEParams::score_lo`,
  `score_hi`), and records and queries are repeated with period 1024 over the slots.
