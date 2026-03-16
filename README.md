# ASCAD Side-Channel Attack Suite

A command-line Python toolkit that implements eleven side-channel attack
algorithms against the [ANSSI ASCAD benchmark dataset](https://github.com/ANSSI-FR/ASCAD)
(AES-128, ATMega8515, first-order boolean masking).

The suite is designed as a learning and research tool: every attack is
self-contained and clearly documented, results are displayed with explicit
key ranks and scores, and a `compare` mode runs all attacks back-to-back so
their efficiency can be directly compared on identical data.

---

## Table of Contents

1. [Background — what is a side-channel attack?](#1-background--what-is-a-side-channel-attack)
2. [The ASCAD dataset](#2-the-ascad-dataset)
   - [Structure](#structure)
   - [The target](#the-target)
   - [Boolean masking and why it matters](#boolean-masking-and-why-it-matters)
3. [Requirements](#3-requirements)
4. [Installation](#4-installation)
5. [Dataset download](#5-dataset-download)
6. [Attacks — theory and implementation](#6-attacks--theory-and-implementation)
   - [Classical first-order attacks](#classical-first-order-attacks)
   - [Higher-order attacks](#higher-order-attacks)
7. [Usage](#7-usage)
   - [Run a single attack](#run-a-single-attack)
   - [Compare all attacks](#compare-all-attacks)
   - [Common options](#common-options)
   - [Attack-specific options](#attack-specific-options)
8. [Understanding the output](#8-understanding-the-output)
9. [Observed results and analysis](#9-observed-results-and-analysis)
   - [Masking and the leakage model](#masking-and-the-leakage-model)
   - [Results with the masked leakage model](#results-with-the-masked-leakage-model)
   - [The polynomial model experiment](#the-polynomial-model-experiment)
10. [Full option reference](#10-full-option-reference)

---

## 1. Background — what is a side-channel attack?

A cryptographic algorithm like AES is mathematically secure: no known shortcut
exists for guessing a 128-bit key by attacking the math. However, a real device
running AES leaks information through its **physical behaviour** — how much
power it draws, how strong an electromagnetic field it emits, how long it takes.
This leakage depends on the data being processed, which in turn depends on the
secret key.

A **side-channel attack** exploits this physical leakage to recover the key
without ever touching the algorithm itself.

The general recipe:

1. Feed the device a large number of known plaintexts while recording its
   power consumption. Each recording is called a **trace**.
2. For each of the 256 possible values of one key byte, *predict* what the
   power consumption should look like under that hypothesis.
3. Compare predictions to measurements. The hypothesis that best explains the
   observed leakage is the correct key byte.
4. Repeat for each of the 16 AES key bytes independently. The full 128-bit key
   is recovered byte by byte.

The different attacks in this suite differ in *how* they score the match between
predictions and measurements (correlation, mutual information, regression, …),
and in *what leakage model* they assume.

---

## 2. The ASCAD dataset

### Structure

ASCAD (ANSSI SCA Database) is the standard public benchmark for side-channel
research, analogous to MNIST for machine learning. It contains
electromagnetic traces recorded from an ATMega8515 8-bit microcontroller
running a first-order boolean-masked AES-128 implementation.

The HDF5 file `ASCAD.h5` contains two groups:

| Group | Traces | Purpose |
|---|---|---|
| `Profiling_traces` | 50 000 | Building leakage models (not used here) |
| `Attack_traces` | 10 000 | Recovering the key — used by all attacks |

Each trace is a 700-sample window cut from a longer EM recording, centred on
the first-round S-box computation for key byte 2. Sample indices correspond to
the interval [45 400 – 46 100] of the original raw capture.

Each trace has associated metadata:

| Field | Shape | Content |
|---|---|---|
| `plaintext` | (16,) uint8 | The 16-byte AES plaintext for this encryption |
| `key` | (16,) uint8 | The AES key — **identical for every trace** |
| `masks` | (16,) uint8 | The random mask bytes applied by the masking scheme |
| `ciphertext` | (16,) uint8 | The resulting ciphertext |

The correct key (verified from the metadata) is:

```
4d fb e0 f2 72 21 fe 10 a7 8d 4a dc 8e 49 04 69
```

**Key byte 2 (0-indexed) = `0xe0` (224 decimal).** This is the byte all
attacks target by default.

### The target

Every attack aims to recover key byte 2 by targeting the computation:

```
intermediate = SBox[ plaintext[2]  XOR  key[2] ]
```

`SBox` is the AES substitution box, a fixed 256-entry lookup table. The
intermediate value ranges from 0x00 to 0xFF (256 possibilities). For a given
plaintext and key hypothesis `k`, the leakage model predicts:

```
predicted_power ∝ HW( SBox[ plaintext[2] XOR k ] )
```

where `HW` is the **Hamming Weight** (number of set bits). On 8-bit
microcontrollers like the ATMega8515, power consumption is closely proportional
to the number of bits that transition to 1 during a computation — hence HW is
an excellent approximation.

For all 256 key byte hypotheses the attack computes a score measuring how well
the prediction explains the observed traces. The hypothesis with the highest
score is the recovered key byte.

### Boolean masking and why it matters

The ATMega implementation uses **first-order boolean masking** as a
countermeasure. Before the S-box, a fresh random byte `r` is drawn and XORed
onto the data. What the device actually computes is:

```
masked_intermediate = SBox[ plaintext[2] XOR key[2] ] XOR r
```

The power consumption leaks from this *masked* value, not the plain
intermediate. Because `r` is freshly randomised for each trace, and because
XORing with a uniform random byte makes `HW(x XOR r)` statistically independent
of `HW(x)` when averaged over many traces, **all standard first-order attacks
fail**: the correct key ends up at rank ~70 out of 256, indistinguishable from
a random guess, regardless of how many traces are used.

This is precisely what masking is designed to achieve. The ASCAD dataset was
published specifically to benchmark attacks against masked implementations.

Defeating masking requires one of:

- **Using the correct leakage model** — predicting `HW(SBox(p⊕k)⊕r)` instead
  of `HW(SBox(p⊕k))`. All first-order attacks in this suite do this
  automatically: at startup the tool scans all 16 mask byte columns stored in
  the ASCAD metadata, identifies the one that best explains the observed leakage,
  and uses that column as the mask `r` for every classical attack. This is a
  **research convenience** — the mask is available because ASCAD exposes it
  explicitly; in a real black-box attack it would be secret.
- **Second-order attacks** — combining leakage from the time sample where `r`
  is loaded with leakage from the time sample where `SBox(p⊕k)⊕r` is computed.
  Their product cancels `r` and exposes `SBox(p⊕k)`. These attacks require no
  mask knowledge at all.

---

## 3. Requirements

| Package | Minimum version | Used for |
|---|---|---|
| Python | 3.10 | — |
| numpy | 1.24 | all attacks |
| h5py | 3.8 | reading the HDF5 dataset |
| requests | 2.28 | downloading the dataset |
| matplotlib | 3.7 | generating PNG plots |
| scikit-learn | 1.3 | `poly_lra`, `unsup_pca`, `unsup_kmeans`, `so_poly_cpa` (degree ≥ 2) |

The script degrades gracefully: if `scikit-learn` is absent the four attacks
that depend on it fall back or are skipped with a clear warning. If
`matplotlib` is absent all plot generation is disabled.

---

## 4. Installation

### 1 — Get the code

```bash
# Option A: clone the repository
git clone <repo-url>
cd side-channel

# Option B: copy sca_attacks.py and requirements.txt into any folder
```

### 2 — Create a virtual environment (recommended)

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

Or individually:

```bash
pip install numpy h5py requests matplotlib scikit-learn
```

### 4 — Verify

```bash
python sca_attacks.py --help
```

---

## 5. Dataset download

The server provides the dataset as a ZIP archive (~4 GB) containing several
HDF5 files. The download command handles everything automatically: it streams
the archive, extracts only the 44 MB `ASCAD.h5` we need, and deletes the
archive.

```bash
python sca_attacks.py --download
```

To save to a custom location:

```bash
python sca_attacks.py --download --download_to D:\datasets\ASCAD.h5
# Then add --dataset D:\datasets\ASCAD.h5 to every subsequent command
```

The archive also contains `ATMega8515_raw_traces.h5` (5.7 GB of unsynchronised
raw captures) and several pre-trained neural network models. These are not
extracted or needed here.

---

## 6. Attacks — theory and implementation

### Classical first-order attacks

These attacks are built on the leakage model `power ∝ HW(SBox[p XOR k])`.
On the ASCAD dataset, which uses boolean masking, the device actually leaks
`HW(SBox[p XOR k] XOR r)`. To account for this, the tool automatically
identifies the relevant mask byte from the ASCAD metadata at startup and
supplies it to every attack, so the correct prediction
`HW(SBox[p XOR k] XOR r)` is used throughout.

Using the mask from the stored metadata is a **research convenience** — on
ASCAD it is provided explicitly so that researchers can study masked
implementations under controlled conditions. In a real black-box attack the
mask would be secret and this approach would not be applicable; one would use
a second-order attack instead.

---

#### `dpa_single` — Single-Bit DPA
*Kocher, Jaffe, Jun (1999)*

The original side-channel attack. For each key hypothesis `k`:

1. Predict one bit of the intermediate value:
   `b = bit_i( SBox[p XOR k] XOR r )` (mask applied automatically).
2. Partition traces into two groups: those where `b = 0` and those where
   `b = 1`.
3. Compute the differential trace: `Δ(t) = mean(group_1, t) − mean(group_0, t)`.
4. Score = `max_t |Δ(t)|`.

The correct key creates a peak in `Δ(t)` at the leaking sample because the
power consumption genuinely differs between the two groups. Wrong keys produce
near-zero differentials because the grouping is arbitrary with respect to actual
power.

**Note:** Only one bit is exploited per run. Use `--bit` to choose which bit.

---

#### `dpa_multi` — Multi-Bit DPA

An extension of single-bit DPA that uses the full Hamming Weight as the
distinguisher. Instead of a binary split, traces are partitioned into
extreme groups: low HW (≤ 2 set bits) versus high HW (≥ 6 set bits) of
`SBox[p XOR k] XOR r`, which maximises the expected power difference.
This is more robust than single-bit DPA because it leverages leakage from
all 8 bits simultaneously.

---

#### `cpa` — Correlation Power Analysis
*Brier, Clavier, Olivier (CHES 2004)*

The standard non-profiling attack. For each key hypothesis `k`:

1. Predict `h[i] = HW( SBox[ plaintext[i] XOR k ] XOR r[i] )` for all N
   traces (mask applied automatically).
2. Compute the Pearson correlation between the predicted vector `h` and the
   actual power at each time sample `t`:

```
ρ(k, t) = Cov(h, power[:, t]) / (σ_h · σ_{power[:, t]})
```

3. Score = `max_t |ρ(k, t)|`.

The implementation is fully vectorised: all 256 key hypotheses are evaluated
simultaneously via a single matrix multiplication, making CPA very fast (~0.3 s
for 10 000 traces).

---

#### `mia` — Mutual Information Analysis
*Gierlichs, Batina, Tuyls, Preneel (CHES 2008)*

Instead of Pearson correlation (which only detects linear relationships), MIA
estimates the **mutual information** between predictions and measurements:

```
MI(k, t) = I( HW(SBox[p XOR k] XOR r) ;  power[:, t] )
```

MI is model-agnostic: it detects any statistical dependency, linear or not.
It is estimated via 2-D histograms. The `--poi_step` option subsamples the
time axis to control the speed/accuracy trade-off.

**Trade-off:** More expressive than CPA in theory, but requires more traces to
estimate MI reliably, and is significantly slower.

---

#### `lra` — Linear Regression Attack
*Schindler, Lemke, Paar (CHES 2005)*

Fits the model `power[t] = α · HW(SBox[p XOR k] XOR r) + β` for each time
sample and scores the key hypothesis by the total explained variance:

```
score(k) = Σ_t  R²(k, t)
```

Since `R²(k, t) = ρ(k, t)²`, LRA is mathematically equivalent to CPA but uses
a different distinguisher (sum-R² instead of max-|ρ|). In practice both give
nearly identical key ranks on this dataset, with LRA marginally more robust when
the leakage is spread across many time samples.

---

#### `poly_lra` — Polynomial LRA

Extends LRA with a non-linear leakage model. Instead of predicting just
`HW(SBox[p XOR k] XOR r)`, the 8 bits of `SBox[p XOR k] XOR r` are
decomposed and used to build polynomial feature interactions:

| Degree | Feature count | Captures |
|---|---|---|
| 2 (default) | 36 | Individual bits + all 28 bit-pair interactions |
| 3 | 120 | + all 56 triple-bit interactions |
| 4 | 330 | + quadruple-bit interactions |
| 5 | 792 | Higher-order couplings |

This model captures leakage that depends on *which specific bits* are set, not
just *how many* — a richer description than Hamming Weight alone.

Fits all T = 700 time samples simultaneously using normal equations with
Tikhonov regularisation. Score = sum of positive R² values across all samples.

**When does higher degree help?** On 32-bit processors, bus contention, carry
propagation, and parallel data paths create genuine bit-interaction leakage that
higher-degree models capture. On the ATMega8515 the HW model is already
near-perfect, so degree > 1 does not improve results on ASCAD (see
[the polynomial model experiment](#the-polynomial-model-experiment)).

---

#### `unsup_pca` — Unsupervised PCA Attack

All attacks above choose their leakage model (HW) before looking at the traces.
The PCA attack is *unsupervised*: it uses **Principal Component Analysis** to
discover structure in the trace distribution directly, with no key knowledge
used for point-of-interest selection.

1. PCA projects the N × 700 trace matrix onto its top `n_components` principal
   directions — those that explain the most variance.
2. The leakage signal (which depends on the intermediate value) adds correlated
   variance across traces, so it should appear in the leading PCs.
3. For each key hypothesis, the Pearson correlation between each PC projection
   and `HW(SBox[p XOR k] XOR r)` is computed. Score = max absolute correlation.

This is "unsupervised" in that PCA finds the directions of maximum variance
without any labelling — but the final scoring uses the masked HW model.

---

#### `unsup_kmeans` — Unsupervised K-Means Attack

Traces from encryptions with similar `HW(SBox[p XOR k])` should have similar
power profiles and thus cluster together naturally.

1. PCA-reduce traces to 50 components for efficiency.
2. K-Means clusters the reduced traces into 9 groups (matching HW values 0–8).
3. For each key hypothesis, measure the Normalised Mutual Information (NMI)
   between cluster assignments and predicted HW values `HW(SBox[p XOR k] XOR r)`.
   The correct key produces the highest NMI.

This is the weakest attack in the suite: K-Means cluster labels are arbitrary
and the alignment with HW classes is noisy. Included as a proof-of-concept for
fully unsupervised key recovery.

---

### Higher-order attacks

These three attacks go beyond the classical first-order model. `masked_cpa`
serves as a research reference using the mask from metadata directly.
`second_order_cpa` and `so_poly_cpa` defeat masking without any mask knowledge
by exploiting the statistical dependency between the two leakage points where
the mask and the masked intermediate are each processed.

---

#### `masked_cpa` — Masked CPA
*Research reference — theoretical CPA upper bound*

Uses the masked leakage model directly with all 16 mask bytes from the ASCAD
metadata. Unlike the classical CPA attack (which receives a single pre-detected
mask column), `masked_cpa` tries every mask byte independently and retains the
one that produces the highest peak correlation for any key hypothesis, providing
the absolute best-case CPA result on this device.

```
h[i] = HW( SBox[ plaintext[i] XOR k ] XOR r[i] )
```

The correlation with actual power is immediately strong (|ρ| ≈ 0.84) because
this predicts exactly what the device leaks.

**Role in this suite:** `masked_cpa` is a *research reference* that answers
the question "what is the theoretical ceiling for CPA on this device?" — and
the answer is clear. The classical first-order attacks (cpa, lra, dpa, …) use
the same leakage model but with a single pre-detected mask column; `masked_cpa`
performs the exhaustive search over all columns. In a real black-box attack
neither would be applicable; one would use `second_order_cpa` instead.

---

#### `second_order_cpa` — Second-Order CPA
*No mask knowledge required*

A practical attack that defeats masking without needing to know `r`.

**Principle:** The device computes two operations that both involve `r`:
- At time `t_mask`: the mask `r` is loaded from memory → power leaks `HW(r)`.
- At time `t_sbox`: `SBox(p⊕k) ⊕ r` is computed → power leaks `HW(SBox(p⊕k)⊕r)`.

If we multiply the centred leakages at both points:

```
L_combined[i] = (power[i, t_mask] − μ_mask) × (power[i, t_sbox] − μ_sbox)
```

the mask cancels in expectation:

```
E[L_combined] ∝ Cov(HW(r), HW(SBox(p⊕k)⊕r))
              ∝ HW(SBox(p⊕k))
```

Standard CPA applied to the combined traces then recovers the key.

**Implementation:**

1. Find `t_mask` automatically by correlating `HW(mask_j)` with the traces for
   each of the 16 mask bytes `j`, and picking the time sample with the highest
   peak. On ASCAD, the mask leaks most strongly at **sample 156** with
   `|ρ| = 0.65`.
2. Compute the combined traces: `combined[:, t] = centred(power[:, t_mask]) × centred(power[:, t])` for all t.
3. Run standard CPA (Pearson correlation) on the combined traces using
   `HW(SBox[p XOR k])` as the prediction.

Mask bytes from metadata are used only in step 1 to *locate* `t_mask`. The
actual key recovery in steps 2–3 uses no mask knowledge at all.

---

#### `so_poly_cpa` — Second-Order Polynomial CPA
*Non-linear extension of second_order_cpa*

Extends `second_order_cpa` along two independent axes of non-linearity.

**Axis 1 — combination function** (`--so_combination`):

| Value | Formula | Notes |
|---|---|---|
| `product` | `(L₁−μ₁)(L₂−μ₂)` | Standard centred product |
| `abs_diff` | `\|L₁_norm − L₂_norm\|` | L¹ combination; useful when leakage amplitudes are similar |
| `sq_diff` | `(L₁_norm − L₂_norm)²` | L² combination; emphasises large differences |

For `abs_diff` and `sq_diff` both leakage vectors are normalised to unit
variance before subtraction so their amplitudes are comparable.

**Axis 2 — prediction model degree** (`--so_degree`):

After computing the combined traces, instead of correlating with `HW(SBox[p⊕k])`
(degree 1, the standard HW model), polynomial features of the 8 bits of
`SBox[p⊕k]` are used as predictors — the same model as `poly_lra` but applied
to the second-order combined signal.

The motivation: after masking cancellation, the expected combined signal is
actually a non-trivial function of all 8 bits of `SBox(p⊕k)`, not simply its
Hamming Weight. A polynomial bit model can in principle fit this function more
accurately. See [observed results](#the-polynomial-model-experiment) for what
happens in practice on ASCAD.

When `--so_degree 1`, the output is identical to `second_order_cpa` (useful
as a sanity check).

---

## 7. Usage

### Run a single attack

```bash
# Classical first-order attacks (use masked leakage model automatically)
python sca_attacks.py --attack cpa             --n_traces 10000
python sca_attacks.py --attack dpa_single      --n_traces 10000
python sca_attacks.py --attack dpa_multi       --n_traces 10000
python sca_attacks.py --attack mia             --n_traces 10000
python sca_attacks.py --attack lra             --n_traces 10000
python sca_attacks.py --attack poly_lra        --n_traces 10000
python sca_attacks.py --attack unsup_pca       --n_traces 10000
python sca_attacks.py --attack unsup_kmeans    --n_traces 10000

# Higher-order attacks (mask-knowledge reference + mask-agnostic)
python sca_attacks.py --attack masked_cpa         --n_traces 10000
python sca_attacks.py --attack second_order_cpa   --n_traces 10000
python sca_attacks.py --attack so_poly_cpa        --n_traces 10000
```

### Compare all attacks

Runs every algorithm in sequence and prints a summary table plus a comparison
plot saved to `sca_results/comparison.png`.

```bash
python sca_attacks.py --attack compare --n_traces 10000
```

### Common options

#### Number of traces

The dataset has 10 000 attack traces. Using all of them gives the most reliable
results. Fewer traces are faster but give higher key ranks for the weaker attacks.

```bash
python sca_attacks.py --attack second_order_cpa --n_traces 500    # fast demo
python sca_attacks.py --attack second_order_cpa --n_traces 10000  # full dataset
```

#### Key-rank evolution

Add `--rank_evolution` to generate an additional plot showing how the key rank
drops as more traces are added. This is the standard way to quantify attack
efficiency.

```bash
python sca_attacks.py --attack second_order_cpa --n_traces 10000 --rank_evolution
```

#### Target key byte

The default is byte 2, which is the byte whose S-box computation falls within
the 700-sample trace window. Changing this without a matching dataset will not
produce meaningful results.

```bash
python sca_attacks.py --attack cpa --target_byte 2   # default
```

#### Suppress plots / custom output directory

```bash
python sca_attacks.py --attack compare --no_plot
python sca_attacks.py --attack compare --output_dir my_results/
```

#### Reproducibility

```bash
python sca_attacks.py --attack compare --seed 0
```

---

### Attack-specific options

#### `dpa_single` — `--bit`

Which bit of `SBox(p XOR k)` to target (0 = LSB, 7 = MSB). Different bits
can have different SNR depending on the routing in the chip.

```bash
python sca_attacks.py --attack dpa_single --bit 0   # default
python sca_attacks.py --attack dpa_single --bit 5
```

#### `mia` — `--mia_bins`, `--poi_step`

`--mia_bins` controls the histogram resolution for MI estimation (more bins =
finer resolution, needs more traces). `--poi_step` subsamples the time axis;
every 5th sample is evaluated by default.

```bash
python sca_attacks.py --attack mia --mia_bins 9 --poi_step 5    # default
python sca_attacks.py --attack mia --mia_bins 16 --poi_step 1   # accurate, slow
python sca_attacks.py --attack mia --mia_bins 5 --poi_step 20   # fast, coarse
```

#### `poly_lra` — `--poly_degree`

```bash
python sca_attacks.py --attack poly_lra --poly_degree 2   # quadratic (default)
python sca_attacks.py --attack poly_lra --poly_degree 3   # cubic
```

#### `unsup_pca` — `--pca_components`

```bash
python sca_attacks.py --attack unsup_pca --pca_components 20   # default
python sca_attacks.py --attack unsup_pca --pca_components 50
```

#### `unsup_kmeans` — `--kmeans_clusters`

```bash
python sca_attacks.py --attack unsup_kmeans --kmeans_clusters 9   # default (HW 0-8)
```

#### `so_poly_cpa` — `--so_degree`, `--so_combination`

```bash
# Standard (equivalent to second_order_cpa)
python sca_attacks.py --attack so_poly_cpa --so_degree 1 --so_combination product

# Quadratic bit model, centred product
python sca_attacks.py --attack so_poly_cpa --so_degree 2 --so_combination product

# Cubic bit model, absolute difference combination
python sca_attacks.py --attack so_poly_cpa --so_degree 3 --so_combination abs_diff

# Degree-1 with squared difference combination
python sca_attacks.py --attack so_poly_cpa --so_degree 1 --so_combination sq_diff
```

---

## 8. Understanding the output

### Single-attack result box

```
┌──────────────────────────────────────────────────────────┐
│  ATTACK : 2nd-Order CPA                                  │
│  Traces : 10000       Time:   1.24s                      │
├──────────────────────────────────────────────────────────┤
│  Correct key byte : 0xe0  (224)                          │
│  Correct key score: 0.307142                             │
│  Key rank         : 0                                    │
│  ✔  SUCCESS — correct key is ranked #1!                  │
├──────────────────────────────────────────────────────────┤
│  Rank  Key      Score                                    │
│  ────────────────────────────────────────────────────    │
│  0     0xe0     0.307142   ◄ correct                     │
│  1     0x3f     0.198201                                 │
│  2     0x12     0.187443                                 │
│  ...                                                     │
└──────────────────────────────────────────────────────────┘
```

- **Key rank 0** — correct key has the highest score. Attack succeeded.
- **Key rank 1–5** — near-miss; a few hundred extra traces usually suffice.
- **Key rank > 10** — the attack is struggling. Either more traces are needed,
  or the leakage model does not match this device (see analysis below).

### Comparison table

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                    SIDE-CHANNEL ATTACK COMPARISON                          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Correct key byte: 0xe0  (224)   — all attacks use HW(SBox[p^k]^r)        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Attack                   Rank   Time(s)  Score_correct  Result            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Single-Bit DPA              0     0.52       —           ✔ SUCCESS        ║
║  Multi-Bit DPA               0     0.61       —           ✔ SUCCESS        ║
║  CPA (Pearson)               0     0.34       0.838240    ✔ SUCCESS        ║
║  MIA (Mutual Info)           0    42.10       —           ✔ SUCCESS        ║
║  Linear Regression           0     0.36       —           ✔ SUCCESS        ║
║  Polynomial LRA              0     4.20       —           ✔ SUCCESS        ║
║  Unsupervised PCA            0     1.10       —           ✔ SUCCESS        ║
║  Unsupervised K-Means       low   18.30       —           ~ low rank       ║
║  Masked CPA (reference)      0     0.51       0.838240    ✔ SUCCESS        ║
║  2nd-Order CPA               0     1.24       0.307142    ✔ SUCCESS        ║
║  2nd-Order Poly CPA          0     1.30       0.307142    ✔ SUCCESS        ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

### Plots saved to `sca_results/`

| File | Contents |
|---|---|
| `cpa_(pearson).png` | Score distribution + 256 correlation traces (correct key in red) |
| `2nd-order_cpa.png` | Same, showing combined-trace correlations |
| `comparison.png` | Three panels: key ranks, score margins, computation times |
| `*_rank_evolution.png` | Key rank vs. number of traces (with `--rank_evolution`) |

---

## 9. Observed results and analysis

All results below were measured on the full 10 000 attack traces of `ASCAD.h5`,
targeting key byte 2 (`0xe0`).

### Masking and the leakage model

The ATMega8515 uses first-order boolean masking: the device computes
`SBox(p⊕k) ⊕ r` where `r` is a freshly drawn random byte per trace. Power
consumption leaks from this *masked* value — `HW(SBox(p⊕k)⊕r)` — not from
the plain intermediate `HW(SBox(p⊕k))`.

With the wrong model (predicting `HW(SBox(p⊕k))`), every first-order attack
fails on ASCAD. The correct key sits at rank 60–90, no better than a random
guess, because with `r` uniformly random the leakage averaged over traces is
statistically independent of the key. The maximum achievable Pearson correlation
between `HW(SBox(p⊕k))` and actual power is only **0.028** across 10 000
traces — pure noise. This is precisely what boolean masking is designed to
achieve.

**How this suite addresses it:** At startup, `find_best_mask_byte()` runs a
fast CPA scan over all 16 mask byte columns stored in the ASCAD metadata,
identifies the column that achieves the highest peak correlation for any key
hypothesis (mask byte 0, peak |ρ| = 0.65), and supplies it to every
first-order attack. All attacks therefore use `HW(SBox[p⊕k]⊕r)` as their
prediction throughout.

This is a **research approach** — the mask is available because ASCAD exposes
it explicitly to allow researchers to study masked implementations under
controlled conditions. In a real black-box attack the mask bytes would be
secret and one would use `second_order_cpa` instead.

### Results with the masked leakage model

| Attack | Key rank | Notes |
|---|---|---|
| `cpa` | **0** | |ρ| ≈ 0.84 with correct model |
| `lra` | **0** | Mathematically equivalent to CPA |
| `dpa_multi` | **0** | HW grouping now aligned with actual leakage |
| `dpa_single` | **0** | Single-bit split now picks the informative bit |
| `mia` | **0** | MI non-zero for correct key once model is right |
| `poly_lra` | **0** | Bit decomposition of masked intermediate |
| `unsup_pca` | **0** | PC projections correlated with correct HW predictions |
| `unsup_kmeans` | **0** or low | Clustering weakest; alignment with HW classes noisy |
| `masked_cpa` | **0** | Reference: exhaustive scan over all 16 mask bytes, |ρ| = 0.84 |
| `second_order_cpa` | **0** | No mask knowledge; rank 0 from ~500 traces |
| `so_poly_cpa` (degree=1) | **0** | Identical to second_order_cpa at degree 1 |

**`masked_cpa`** is the theoretical reference: it exhaustively scans all 16
mask columns and achieves the maximum possible CPA correlation (0.84). The
classical attacks (cpa, lra, …) use a single pre-detected column and deliver
equivalent results in practice.

**`second_order_cpa`** recovers the key without any mask knowledge by
automatically detecting that the mask `r` leaks at **sample 156** (|ρ| = 0.65).
The centred-product combination of that sample with the rest of the trace
cancels `r` and restores the correlation with `HW(SBox(p⊕k))`. Rank 0 is
reliably achieved with ~500 traces — a practically applicable result against
a real protected implementation.

### The polynomial model experiment

We tested `so_poly_cpa` with polynomial prediction degrees 1–3 and all three
combination functions on 1 000 traces:

| Combination | Degree | Key rank | Score |
|---|---|---|---|
| `product` | 1 | **0** | 0.287 |
| `product` | 2 | 119 | 24.6 |
| `product` | 3 | 37 | 67.3 |
| `abs_diff` | 1 | **0** | 0.201 |
| `abs_diff` | 2 | 62 | 27.4 |
| `abs_diff` | 3 | 32 | 68.4 |
| `sq_diff` | 1 | **0** | 0.208 |
| `sq_diff` | 2 | 99 | 26.6 |
| `sq_diff` | 3 | 26 | 69.9 |

**Degree > 1 performs worse on ASCAD, not better.**

This is a meaningful result, not a bug. The ATMega8515 is a classic 8-bit
microcontroller whose power consumption follows the Hamming Weight model
almost exactly. The degree-1 (HW) model is already near-optimal for this device.

Adding polynomial features (degree 2 = 36 features, degree 3 = 120 features)
does not improve the model fit to the true signal — it only adds noise
dimensions. With 1 000 traces and 700 time samples, the regression overfits:
it finds spuriously high R² values for *multiple* wrong key hypotheses as well
as the correct one, degrading the discrimination. The score values themselves
jump dramatically (0.29 → 24 → 67) because sum-R² grows with model complexity
regardless of whether the extra features carry signal.

**Where polynomial models genuinely help:** 32-bit processors operating on
multiple bytes simultaneously, implementations with carry-chain leakage, bus
contention or parallel execution paths, and any device where a particular
combination of bits (not just their count) determines power draw. In those
settings the HW model is a poor approximation and higher-degree features
capture the true leakage structure.

The three combination functions (`product`, `abs_diff`, `sq_diff`) give similar
results at degree 1. `product` has slightly higher correlation and is
theoretically better motivated as the standard second-order combination.
`abs_diff` and `sq_diff` are included for completeness and for comparison on
other datasets.

---

## 10. Full option reference

```
usage: sca_attacks.py [-h]
    [--dataset PATH] [--download] [--download_to PATH] [--split {Attack,Profiling}]
    [--attack ATTACK] [--n_traces N] [--target_byte B]
    [--bit {0-7}]
    [--mia_bins N] [--poi_step N]
    [--poly_degree {2-6}]
    [--pca_components N] [--kmeans_clusters N]
    [--so_degree {1-6}] [--so_combination {product,abs_diff,sq_diff}]
    [--output_dir DIR] [--no_plot] [--rank_evolution] [--seed N]

Dataset
  --dataset PATH        Path to ASCAD HDF5 file                (default: ASCAD.h5)
  --download            Download and extract dataset then exit
  --download_to PATH    Destination path for download          (default: ASCAD.h5)
  --split               HDF5 group to load                     (default: Attack)

Attack selection
  --attack              One of: dpa_single, dpa_multi, cpa, mia, lra,
                        poly_lra, unsup_pca, unsup_kmeans,
                        masked_cpa, second_order_cpa, so_poly_cpa, compare
                                                               (default: cpa)
  --n_traces N          Traces to load (max 10000 for Attack)  (default: 2000)
  --target_byte B       AES key byte index 0–15                (default: 2)

DPA options
  --bit B               Bit of SBox output for dpa_single 0–7  (default: 0)

MIA options
  --mia_bins N          Histogram bins for MI estimation        (default: 9)
  --poi_step N          Time-sample stride (higher = faster)    (default: 5)

Polynomial LRA options
  --poly_degree D       Degree for poly_lra 2–6                 (default: 2)

Unsupervised options
  --pca_components N    PCA components for unsup_pca            (default: 20)
  --kmeans_clusters N   K-Means clusters for unsup_kmeans       (default: 9)

Second-order polynomial CPA options
  --so_degree D         Prediction model degree for so_poly_cpa 1–6
                        1 = HW (identical to second_order_cpa)  (default: 2)
  --so_combination      Combination function: product, abs_diff, sq_diff
                                                               (default: product)

Output
  --output_dir DIR      Directory for PNG plots                 (default: sca_results)
  --no_plot             Disable all plot generation
  --rank_evolution      Compute and plot key rank vs trace count (slower)
  --seed N              NumPy random seed                       (default: 42)
```
