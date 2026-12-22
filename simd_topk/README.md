# SIMD Bitonic top-K local filter

Selects the `K_out` nearest records of one cloud under CKKS, without decryption and without interaction. All distances
are packed in one ciphertext, and one layer performs all its comparisons at once. The compared positions depend only on
the public values `N` and `K_out`.

1. **Phase 1:** split the `N` slots into blocks of `K_out` and sort them in alternating directions.
2. **Phase 2:** compare blocks in pairs, keep the smaller half, merge, repeat until one block is left.

The result is the first `K_out` slots, in no guaranteed order. With r = log2 `K_out` and m = log2 `N`, the number of
layers is r(r+1)/2 + (m−r) + (m−r−1)·r, i.e. 35 / 41 / 46 for `N` = 2048 and `K_out` = 8 / 16 / 32.

- **Ties:** the sorted key is distance × N + index, so all keys differ.
- **Comparator:** f3(x) = (35x − 35x³ + 21x⁵ − 5x⁷)/16 composed 28 times. This number is chosen for digits and
  `N` = 2048; recompute it from the smallest key gap for other data.
- **Labels:** 10 one-hot ciphertexts moved with the same swap bit as the distances.

## Programs

| File | Purpose |
|---|---|
| `simd_topk.py` | filter; modes `plain`, `probe` (one layer), `run` |
| `enc_dist.py` | encrypted distance + filter |
| `multicloud.py` | full flow: clouds, PRE, coordinator sort, vote, ArgMax, PRE to the querist |
| `count_ops.py`, `ct_size.py` | operation counts, ciphertext and key sizes |
| `boot_prec.py`, `boot_fill.py` | bootstrapping precision; effect of the filler in unused slots |
| `pick_close_votes.py` | lists the test queries with a small vote margin |

## Run

The options below are the ones behind the main results. They are **not** the program defaults.

```bash
# not 128-bit secure (ring 2^13), about 6 min and 2.2 GB per query
python3 enc_dist.py run --queries 0 --kout 8 --clean --onehot --fill random
# 128-bit (ring 2^17), about 2 h 11 min and 32 GB per query
python3 enc_dist.py run --secure --prec 17 --queries 0 --kout 8 --clean --onehot --fill random
# not 128-bit secure, 2 clouds, about 15 min and 6 GB for one query
python3 multicloud.py run --clouds 2 --k 5 --queries 0 --clean --fill random --check
```

| Option | Effect |
|---|---|
| `--clean` | refreshes the swap bit, so distances and labels are bootstrapped about every 9 layers instead of every layer |
| `--fill random` | fills unused slots with public random ±0.5 instead of 0.5 |
| `--prec` | precision argument of the 2-iteration bootstrapping: 18 for ring 2^13, 17 for ring 2^17 |

New output goes to `out/`. The rows behind the tables below are in `results/`.

## Results

AMD Ryzen 7 9800X3D, 16 threads, WSL2 with 31 GB RAM + 64 GB swap. UCI digits: 1297 records padded to 2048, 500 test
queries. "Correct" means the selected set equals the exact top-`K_out`.

### One cloud: encrypted distance + filter

| `K_out` | Security | Queries | Correct | Filter time per query | Bootstraps | Peak RAM |
|---|---|---|---|---|---|---|
| 8 | **128-bit** | 0–4 | 5/5 | 7861.6 s (query 4 only) | 300 | 32.16 GB |
| 16 | **128-bit** | 0 | 1/1 | 9499.5 s | 357 | 32.17 GB |
| 32 | **128-bit** | 0 | 1/1 | 11007.6 s | 406 | 32.17 GB |
| 8 | not 128-bit | 0–9 | 10/10 | mean 372.3 s | 300 | 2.19 GB |
| 16 | not 128-bit | 0–2 | 3/3 | 436.9–442.9 s | 357 | 2.19 GB |
| 32 | not 128-bit | 0–2 | 3/3 | 493.2–497.5 s | 406 | 2.19 GB |

At 128-bit, the final distance error is 2.65e-9 to 4.33e-9; the smallest key gap is 2.68e-8. For `K_out` = 8 only the time
of query 4 is usable: queries 1, 2 and 3 were paused during the run, and query 0 slowed down for an unknown reason.

### Two clouds: full flow (not 128-bit secure, ring 2^13, `K_out` = 8, k = 5)

| Queries | Label equals plaintext k-NN | Filter per cloud | Coordinator | Peak RAM |
|---|---|---|---|---|
| 0–9 | 10/10 | mean 331.4 s | mean 119.9 s | 5.99 GB |
| the 11 queries with a one-vote margin | 11/11 | mean 360.5 s | mean 133.7 s | 5.99 GB |

The second group was selected on purpose, so it says nothing about overall accuracy: plaintext k-NN itself misclassifies
5 of these 11. A tie for first place does not occur in the 500 queries and is untested under encryption.
`results_multicloud.csv` has three rows for query 0; two of them come from the operation-count and size measurements.

### Configurations that failed

| Configuration | What happened | Fix |
|---|---|---|
| 128-bit, without `--clean`, query 0 | wrong result: bootstrapping errors added up to 7.1e-8, above the key gap | `--clean` |
| 128-bit, `--clean`, filler 0.5, query 2 | one pair of equal-distance records swapped the wrong way at layer 14; the final set was still correct | `--fill random` |

These rows are in `results.csv`, `results_v2.csv` and `results_encdist.csv`.

### Communication per query, 2 clouds

| Transfer | Ring 2^13, measured | 128-bit, computed |
|---|---|---|
| Querist → each cloud (64 ciphertexts) | 311 MB | 4.97 GB |
| Each cloud → coordinator (11 ciphertexts) | 11.6 MB | 185 MB |
| Coordinator → querist (1 ciphertext) | 0.79 MB | 12.6 MB |
| Total | 646 MB | 10.3 GB |

The 128-bit column multiplies ciphertext sizes measured at 128-bit by the counts and levels observed at ring 2^13.
