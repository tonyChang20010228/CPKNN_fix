# SIMD Bitonic top-K local filter

Selects the `K_out` nearest records of one cloud under CKKS, without decryption and without interaction. All distances
are packed in one ciphertext, and one layer performs all its comparisons at once. The compared positions depend only on
the public values `N` and `K_out`.

1. **Phase 1:** split the `N` slots into blocks of `K_out` and sort them in alternating directions.
2. **Phase 2:** compare blocks in pairs, keep the smaller half, merge, repeat until one block is left.

The result is the first `K_out` slots, in no guaranteed order. With r = log2 `K_out` and m = log2 `N`, the number of
layers is r(r+1)/2 + (m−r) + (m−r−1)·r, i.e. 35 / 41 / 46 for `N` = 2048 and `K_out` = 8 / 16 / 32.

- **Ties:** the sorted key is distance × N + index, so all keys differ.
- **Comparator:** f3(x) = (35x − 35x³ + 21x⁵ − 5x⁷)/16 composed 28 times. This number was chosen for digits and
  `N` = 2048 and is also used for Letter and ISOLET; recompute it from the smallest key gap for other data.
- **Labels:** one one-hot ciphertext per class (10 for digits, 26 for Letter and ISOLET), moved with the same swap bit as the distances.

## Programs

| File | Purpose |
|---|---|
| `simd_topk.py` | filter; modes `plain`, `probe` (one layer), `run` |
| `enc_dist.py` | encrypted distance + filter |
| `multicloud.py` | full flow: clouds, PRE, coordinator sort, vote, ArgMax, PRE to the querist |
| `multicloud_split.py` | same circuit, one process per party, ciphertexts exchanged as files; needed for 128-bit with 32 GB RAM; can resume |
| `multicloud_data.py` | `multicloud.py` for Letter, ISOLET and digits; `--only-cloud m` runs the filter of one cloud |
| `multicloud_split_data.py` | `multicloud_split.py` for Letter, ISOLET and digits; `--packed-query --merge` selects the newer version, see below |
| `count_ops.py`, `ct_size.py` | operation counts, ciphertext and key sizes |
| `boot_prec.py`, `boot_fill.py` | bootstrapping precision; effect of the filler in unused slots |
| `pick_close_votes.py` | lists the test queries with a small vote margin |

## Run

The options below are the ones behind the main results. They are **not** the program defaults.

```bash
# not 128-bit secure (ring 2^13), about 6 min and 2.2 GB per query
python3 enc_dist.py run --queries 0 --kout 8 --clean --onehot --fill random
# 128-bit (ring 2^17), about 2 h 14 min and 32 GB per query
python3 enc_dist.py run --secure --prec 17 --queries 0 --kout 8 --clean --onehot --fill random
# not 128-bit secure, 2 clouds, about 15 min and 6 GB for one query
python3 multicloud.py run --clouds 2 --k 5 --queries 0 --clean --fill random --check
# 128-bit, 2 clouds, one process per party, about 4 h 40 min and 32 GB for one query.
# --dir receives the secret keys and about 10 GB of ciphertexts; use a private local directory
python3 multicloud_split.py run --secure --prec 17 --clouds 2 --k 5 --kout 8 --queries 0 --clean --fill random --dir ~/cpknn_split
# not 128-bit secure, Letter, 5 clouds, about 1 h 20 min and 9.3 GB for one query (--data letter is the default)
python3 multicloud_data.py run --clouds 5 --k 5 --kout 8 --queries 0 --clean --fill random --check
# 128-bit, newer version, digits, 2 clouds: about 4 h 25 min and 33 GB of RAM + swap for one query
python3 multicloud_split_data.py run --data digits --secure --prec 17 --clouds 2 --k 5 --kout 8 --queries 0 --clean --fill random --packed-query --merge --dir ~/cpknn_split_digits
# 128-bit, newer version, Letter, 2 clouds with 8000 records each: about 10 h 24 min and 48 GB of RAM + swap
python3 multicloud_split_data.py run --data letter --secure --prec 17 --clouds 2 --k 5 --kout 8 --queries 0 --clean --fill random --packed-query --merge --dir ~/cpknn_split_letter
```

`--packed-query` puts all features of the query into one ciphertext per cloud, which the cloud expands itself (the full
replication of Halevi and Shoup, *Algorithms in HElib*, 2014). `--merge` lets the coordinator continue from the clouds'
bitonic outputs instead of sorting all candidates from scratch, and refreshes the votes once before the class comparisons.

Letter needs the UCI file (CC BY 4.0) at `data/letter/raw/letter-recognition.data` in the repository root:

```bash
mkdir -p ../data/letter/raw
curl -L -o ../data/letter/letter.zip https://archive.ics.uci.edu/static/public/59/letter+recognition.zip
unzip ../data/letter/letter.zip -d ../data/letter/raw
```

ISOLET (`--data isolet`, CC BY 4.0) needs `isolet1+2+3+4.data` and `isolet5.data` in `data/isolet/raw/`:

```bash
mkdir -p ../data/isolet/raw
curl -L -o ../data/isolet/isolet.zip https://archive.ics.uci.edu/static/public/54/isolet.zip
unzip ../data/isolet/isolet.zip -d ../data/isolet/raw
gzip -d ../data/isolet/raw/*.Z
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
| 8 | **128-bit** | 0–9 | 10/10 | mean 7993.8 s (queries 4–9) | 300 | 32.16 GB |
| 16 | **128-bit** | 0 | 1/1 | 9499.5 s | 357 | 32.17 GB |
| 32 | **128-bit** | 0 | 1/1 | 11007.6 s | 406 | 32.17 GB |
| 8 | not 128-bit | 0–9 | 10/10 | mean 372.3 s | 300 | 2.19 GB |
| 16 | not 128-bit | 0–2 | 3/3 | 436.9–442.9 s | 357 | 2.19 GB |
| 32 | not 128-bit | 0–2 | 3/3 | 493.2–497.5 s | 406 | 2.19 GB |

At 128-bit, the final distance error is 2.65e-9 to 4.33e-9; the smallest key gap is 2.68e-8. For `K_out` = 8 only the
times of queries 4–9 are usable (7861.6–8162.8 s): queries 1, 2 and 3 were paused during the run, and query 0 slowed
down for an unknown reason.

### Two clouds: full flow (not 128-bit secure, ring 2^13, `K_out` = 8, k = 5)

| Queries | Label equals plaintext k-NN | Filter per cloud | Coordinator | Peak RAM |
|---|---|---|---|---|
| 0–9 | 10/10 | mean 331.4 s | mean 119.9 s | 5.99 GB |
| the 11 queries with a one-vote margin | 11/11 | mean 360.5 s | mean 133.7 s | 5.99 GB |

The second group was selected on purpose, so it says nothing about overall accuracy: plaintext k-NN itself misclassifies
5 of these 11. With k = 5 a tie for first place does not occur in the 500 queries; ties for other k are tested below.
`results_multicloud.csv` has three rows for query 0; two of them come from the operation-count and size measurements.

### Two clouds: full flow, 128-bit, query 0 (`multicloud_split.py`, `K_out` = 8, k = 5)

| Stage | Time | Bootstraps | Result |
|---|---|---|---|
| Querist: encrypt and write 128 ciphertexts | 32.3 s | 0 | – |
| Cloud 0: filter (649 records, 31 layers) | 7140.4 s | 269 | top 8 correct |
| Cloud 1: filter (648 records, 31 layers) | 6926.1 s | 269 | top 8 correct |
| Mask + PRE, per cloud | 0.49 s | 0 | – |
| Coordinator: sort 16 candidates (10 layers) | 2241.4 s | 88 | order correct |
| Coordinator: vote + ArgMax | 261.7 s | 10 | label equals plaintext k-NN |

Peak RAM of one process: 32.19 GB. The distance error is at most 3.06e-9 in the clouds and 2.59e-9 in the coordinator;
the smallest key gap is 2.68e-8. This is one query with a unanimous vote (5:0), so it shows feasibility, not accuracy.
The parties ran one after another on the same machine.

### Full flow at 128-bit in four settings, before and after `--packed-query --merge`

One query each (query 0, `K_out` = 8, k = 5). All labels equal plaintext k-NN in both versions. Before → after:

| Setting | Filter per cloud | Coordinator | Coordinator bootstraps | Query per cloud | Total traffic | Peak RAM + swap, after |
|---|---|---|---|---|---|---|
| digits, 2 clouds | 6926.1–7140.4 → 6877.9–6985.8 s | 2503.1 → 1891.6 s | 98 → 75 | 4966.6 → 21.0 MB | 10.3 → 0.42 GB | 33.3 GB |
| ISOLET, 2 clouds | 10941.4–10984.9 → 11469.0–11592.5 s | 4227.4 → 3135.7 s | 154 → 107 | 47880.8 → 29.4 MB | 96.8 → 1.09 GB | 41.4 GB |
| Letter, 5 clouds | 11453.0–11784.4 → 11170.2–11612.0 s | 7412.5 → 5573.9 s | 241 → 195 | 1241.6 → 16.8 MB | 8.8 → 2.64 GB | 41.7 GB |
| Letter, 2 clouds (`N` = 8192) | 16479.7–16676.1 → 16582.9–16586.2 s | 5450.0 → 4035.2 s | 157 → 107 | 1241.6 → 16.8 MB | 3.1 → 0.61 GB | 48.2 GB |

- With the parties one after another, the whole flow took 4 h 25 min for digits (before: about 4 h 39 min), about 7 h 25 min
  for ISOLET (7 h 35 min), 10 h 24 min for Letter with 2 clouds (10 h 48 min), and 17 h 28 min for Letter with 5 clouds.
- ISOLET after: the computer slept for 8 h 9 min during the filter of cloud 0. The result was correct, but that time is not
  usable, so this filter was repeated alone with the same keys and query ciphertext; the table shows the repeated 11469.0 s,
  and the 7 h 25 min are calculated from the separately measured stages.
- The filter did not get faster. If every cloud had its own machine, filter + coordinator would take 3–10% less time in
  total (calculated), although the coordinator alone takes 24–26% less.
- The full flow ran once per version and setting, and the runs used swap, so the times are only a rough guide. The memory was sampled
  once per minute and may miss higher peaks.
- Letter with 5 clouds, before: in the first run the coordinator's distances could no longer be decrypted after the sort (see
  "Configurations that failed"). The program was fixed and only the coordinator re-run, so the older version has no single end-to-end time.
- Largest distance error in a cloud: 4.49e-9 for Letter with `N` = 8192, against a smallest key gap of 1.53e-8.

The rows are in `results_multicloud_split_data.csv` (before) and `results_multicloud_split_v2.csv` (after); digits before is
in `results_multicloud_split.csv`. The v2 file also has rows where only the coordinator was repeated on stored cloud outputs;
they have an empty `cloud_expand_s`, and their `cloud_*` and `query_mb` columns are those of the earlier run. The first
filter time in the last ISOLET row (41085.8 s) includes the 8 h 9 min of sleep.

### First-place ties and other k (not 128-bit secure, ring 2^13, 2 clouds, `K_out` = 8)

The 13 test queries that have a first-place tie for at least one k in 2–8, each voted with k = 2, …, 8:

- 91/91 labels equal plaintext k-NN. 24 of the 91 votes are exact ties, and all of them go to the lowest class as intended.
- Filter and sort run once per query and are shared by the seven k, so there are 26 filter runs and 13 sorts.
- The queries were selected on purpose, so this is not an accuracy.
- Do not use the times of these rows in `results_multicloud_split.csv`: three runs shared the CPU, and ciphertexts read
  from files were still about 4 times slower to compute on (fixed since, see `Party.load`). The rows with ring 2048 are smoke tests.

### Letter Recognition (16000 records, 16 features, 26 classes)

First 16000 records as database, last 4000 as queries, no quantisation. 5 clouds with 3200 records each (`N` = 4096, 39
layers), `K_out` = 8. Smallest key gap: 1.53e-8.

| Run | Security | Queries | Correct | Filter time | Bootstraps | Distance error | Peak RAM |
|---|---|---|---|---|---|---|---|
| cloud 0, filter only | **128-bit** | 0 | 1/1 | 11296.1 s | 406 | 2.69e-9 | 32.23 GB |
| cloud 0, filter only | not 128-bit | 0–2 | 3/3 | 1713.5–1726.0 s (three at once, 5 threads each) | 406 | at most 2.53e-11 | 2.16 GB |
| 5 clouds, full flow, k = 5 | not 128-bit | 0 | 1/1 | 827.8–844.6 s per cloud | 406 per cloud | – | 9.28 GB |

In this full flow the coordinator took 502.9 s and 241 bootstraps, and the vote was 4:1. The full flows at 128-bit are in
the table above.

### ISOLET (6238 records, 617 features, 26 classes)

Official split: 6238 records as database, 1559 as queries, all features rounded to 0–3. 2 clouds with 3119 records each
(`N` = 4096, 39 layers), `K_out` = 8. Smallest key gap: 1.98e-8. The table covers cloud 0 alone; the full flow at
128-bit is in the table above.

| Run | Security | Queries | Correct | Filter time | Bootstraps | Distance error | Peak RAM |
|---|---|---|---|---|---|---|---|
| cloud 0, filter only | **128-bit** | 0 | 1/1 | not usable, see below | 406 | 3.06e-9 | 32.19 GB |
| cloud 0, filter only | not 128-bit | 0–2 | 3/3 | 1419.3–1458.0 s (three at once, 5 threads each) | 406 | at most 2.68e-11 | 2.21 GB |
| 2 clouds, full flow, k = 5 | not 128-bit | 0 | 1/1 | 725.3–732.6 s per cloud | 406 per cloud | 2.54e-11 | 2.66 GB |

The single-cloud 128-bit run recorded 18087.2 s for the filter, but it was paused by hand for about 5936 s in between, so do not use
that time. Encrypting the records and the query took 241.9 s and the distance 104.5 s, both before the pause.

### Plaintext simulation on Letter and ISOLET

**Nothing in this table is encrypted.** `exp/sim_newdata.cpp` (Windows only) runs the same layers, keys and 28-fold f3
comparator with Gaussian noise of σ = 4e-10, an estimate of the 128-bit bootstrapping error. 2 clouds, `K_out` = 8, all
test queries; the agreement is the same for k = 1, 3, 5 and 7.

| Data | Features | Accuracy of exact k-NN, k = 5 | Label equals exact k-NN |
|---|---|---|---|
| Letter | 16 | 94.47% | 4000/4000 |
| ISOLET, rounded to 0–3 | 617 | 90.57% | 1559/1559 |
| ISOLET, PCA, rounded to 0–15 | 64 | 88.77% | 1559/1559 |

With larger noise the labels still agree but the selected sets do not always: for Letter 7601 of 8000 cloud results are
exact at σ = 1.4e-9 and 1222 of 8000 at σ = 3e-9. PCA is fitted on the whole database, which would need its own privacy
argument. The noise model ignores the error of the encrypted distance and any common shift from bootstrapping.
The full output, with more settings, is in [`../results/sim_newdata.txt`](../results/sim_newdata.txt).

### Configurations that failed

| Configuration | What happened | Fix |
|---|---|---|
| 128-bit, without `--clean`, query 0 | wrong result: bootstrapping errors added up to 7.1e-8, above the key gap | `--clean` |
| 128-bit, `--clean`, filler 0.5, query 2 | one pair of equal-distance records swapped the wrong way at layer 14; the final set was still correct | `--fill random` |
| 128-bit, Letter, 5 clouds, all 24 empty coordinator slots filled with 0.95 | comparing two equal fillers gives the comparator the input 0, which amplifies noise; the distances could not be decrypted after the sort | distinct fillers in 0.91–0.95 (function `pads`) |

Empty coordinator slots exist only if clouds × `K_out` is not a power of two. The cause was confirmed with digits, 3 clouds,
ring 2^11 and `--prec 11` (not 128-bit secure): on the same cloud outputs, equal fillers fail and distinct ones are correct.

The first two rows are in `results.csv`, `results_v2.csv` and `results_encdist.csv`.

### Communication per query, digits, 2 clouds, without `--packed-query`

| Transfer | Ring 2^13, measured | 128-bit, computed |
|---|---|---|
| Querist → each cloud (64 ciphertexts) | 311 MB | 4.97 GB |
| Each cloud → coordinator (11 ciphertexts) | 11.6 MB | 185 MB |
| Coordinator → querist (1 ciphertext) | 0.79 MB | 12.6 MB |
| Total | 646 MB | 10.3 GB |

The 128-bit column multiplies ciphertext sizes measured at 128-bit by the counts and levels observed at ring 2^13. The
later 128-bit run of `multicloud_split.py` wrote the same amounts: 9933.1 MB of query ciphertexts for both clouds, 184.6 MB
per cloud and 12.6 MB for the result.
