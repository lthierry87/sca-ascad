#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASCAD Side-Channel Attack Suite
================================
Comprehensive implementation of classical and ML-based side-channel attacks
against the ANSSI ASCAD benchmark dataset (AES-128, ATMega, boolean masking).

Attacks implemented
-------------------
  dpa_single   : Single-bit Differential Power Analysis (Kocher et al. 1999)
  dpa_multi    : Multi-bit DPA with Hamming Weight leakage model
  cpa          : Correlation Power Analysis (Brier et al. 2004)
  mia          : Mutual Information Analysis (Gierlichs et al. 2008)
  lra          : Linear Regression Attack (Schindler et al. 2005)
  poly_lra     : Polynomial (non-linear) Regression Attack — bit-decomposition model
  unsup_pca    : Unsupervised PCA-based attack (no key labels needed for POI selection)
  unsup_kmeans : Unsupervised K-Means clustering attack
  compare      : Run every attack and display a comparison table + combined plot

Dataset
-------
  ASCAD (ANSSI SCA Database):
  https://github.com/ANSSI-FR/ASCAD
  Download URL: https://www.data.gouv.fr/api/1/datasets/r/e7ab6f9e-79bf-431f-a5ed-faf0ebe9b08e

Usage
-----
  # Download the ~1 GB dataset first:
  python sca_attacks.py --download

  # Run CPA (the gold standard):
  python sca_attacks.py --attack cpa --n_traces 2000

  # Run all attacks and compare:
  python sca_attacks.py --attack compare --n_traces 2000

  # Polynomial regression, degree 3:
  python sca_attacks.py --attack poly_lra --poly_degree 3

  # Single-bit DPA on bit 5 of the S-box output:
  python sca_attacks.py --attack dpa_single --bit 5

  # Target a different key byte:
  python sca_attacks.py --attack cpa --target_byte 5 --n_traces 3000

  # Include key-rank-vs-traces evolution plot:
  python sca_attacks.py --attack cpa --rank_evolution

  # Suppress plots (useful in headless environments):
  python sca_attacks.py --attack compare --no_plot
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np

# ── Optional heavy imports (fail gracefully) ──────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")           # non-interactive backend — works headless
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("Warning: matplotlib not found — plots will be disabled.")

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score
    from sklearn.preprocessing import PolynomialFeatures
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Warning: scikit-learn not found — unsupervised / poly attacks disabled.")


# ══════════════════════════════════════════════════════════════════════════════
# AES UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def _build_aes_sbox() -> np.ndarray:
    """
    Construct the AES S-box programmatically from GF(2^8) arithmetic.
    S(a) = Affine( GF_inv(a) ) where GF is GF(2^8) with polynomial x^8+x^4+x^3+x+1.
    This avoids any transcription errors from hand-coded tables.
    """
    def gf_mul(a: int, b: int) -> int:
        p = 0
        while b:
            if b & 1:
                p ^= a
            b >>= 1
            a <<= 1
            if a & 0x100:
                a ^= 0x11B          # AES irreducible polynomial
        return p

    def gf_inv(x: int) -> int:
        """Multiplicative inverse in GF(2^8): x^(2^8 - 2) = x^(-1)."""
        if x == 0:
            return 0
        result = 1
        for _ in range(254):        # a^254 mod p(x) = a^(-1)
            result = gf_mul(result, x)
        return result

    def affine(b: int) -> int:
        """AES affine transformation: rotated XOR with 0x63."""
        result = 0
        for i in range(8):
            bit = (
                ((b >> i) & 1)
                ^ ((b >> ((i + 4) % 8)) & 1)
                ^ ((b >> ((i + 5) % 8)) & 1)
                ^ ((b >> ((i + 6) % 8)) & 1)
                ^ ((b >> ((i + 7) % 8)) & 1)
                ^ ((0x63 >> i) & 1)
            )
            result |= bit << i
        return result

    return np.array([affine(gf_inv(i)) for i in range(256)], dtype=np.uint8)


AES_SBOX: np.ndarray = _build_aes_sbox()
HW_TABLE: np.ndarray = np.array(
    [bin(i).count("1") for i in range(256)], dtype=np.uint8
)


def intermediate(plaintexts: np.ndarray, key_byte: int) -> np.ndarray:
    """SBox[ p XOR k ] for every plaintext byte p."""
    return AES_SBOX[plaintexts ^ key_byte]


def hw(x: np.ndarray) -> np.ndarray:
    """Hamming weight via lookup table (vectorised)."""
    return HW_TABLE[x]


# ══════════════════════════════════════════════════════════════════════════════
# DATASET — DOWNLOAD & LOAD
# ══════════════════════════════════════════════════════════════════════════════

DATASET_URL = (
    "https://www.data.gouv.fr/api/1/datasets/r/e7ab6f9e-79bf-431f-a5ed-faf0ebe9b08e"
)
DEFAULT_DATASET_PATH = "ASCAD.h5"
DEFAULT_TARGET_BYTE  = 2
DEFAULT_N_TRACES     = 2000


def download_dataset(dest: str = DEFAULT_DATASET_PATH) -> None:
    """
    Stream-download the ASCAD ZIP archive and extract ASCAD.h5 from it.

    The data.gouv.fr URL serves a ZIP (~4 GB) that contains several HDF5 files.
    We stream it to a temporary .zip file, extract only the 44 MB ASCAD.h5, then
    delete the archive.
    """
    if not HAS_REQUESTS:
        sys.exit("Install requests first:  pip install requests")

    import zipfile
    import shutil

    zip_path = dest + ".download.zip"

    print(f"Downloading ASCAD archive → {zip_path}")
    print(f"URL: {DATASET_URL}")
    print("Note: the archive is ~4 GB — this may take a while.\n")

    resp = requests.get(DATASET_URL, stream=True, allow_redirects=True, timeout=60)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    downloaded = 0
    chunk_size = 1024 * 1024          # 1 MB

    with open(zip_path, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if not chunk:
                continue
            fh.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = 100.0 * downloaded / total
                bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
                mb_done  = downloaded / (1024 ** 2)
                mb_total = total      / (1024 ** 2)
                print(
                    f"\r  [{bar}] {pct:5.1f}%  ({mb_done:.0f}/{mb_total:.0f} MB)",
                    end="",
                    flush=True,
                )

    print(f"\nExtracting ASCAD.h5 from archive …")
    _H5_PATH_IN_ZIP = "ASCAD_data/ASCAD_databases/ASCAD.h5"
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        # Find the target entry (robust to minor path variations)
        target = next((n for n in names if n.endswith("ASCAD_databases/ASCAD.h5")), None)
        if target is None:
            # Fall back: first .h5 that isn't a model file
            target = next((n for n in names if n.endswith(".h5") and "model" not in n.lower()), None)
        if target is None:
            os.remove(zip_path)
            sys.exit(f"Could not locate ASCAD.h5 inside the archive.\nEntries: {names}")
        z.extract(target, ".")

    # Move extracted file to dest and clean up
    os.replace(target, dest)
    shutil.rmtree(target.split("/")[0], ignore_errors=True)
    os.remove(zip_path)

    size = os.path.getsize(dest)
    print(f"Done.  {dest}  ({size / 1024**2:.1f} MB)\n")


def load_dataset(
    path: str,
    n_traces: int | None = None,
    split: str = "Attack",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load power traces and metadata from an ASCAD HDF5 file.

    Returns
    -------
    traces    : float32 array of shape (N, T)
    metadata  : structured array with fields 'plaintext', 'key', …
    """
    if not HAS_H5PY:
        sys.exit("Install h5py first:  pip install h5py")
    if not os.path.exists(path):
        sys.exit(
            f"Dataset not found at '{path}'.\n"
            f"Run:  python sca_attacks.py --download"
        )
    # Detect ZIP downloaded before the auto-extract fix was in place
    with open(path, "rb") as _f:
        _magic = _f.read(4)
    if _magic[:2] == b"PK":
        sys.exit(
            f"'{path}' is a ZIP archive, not an HDF5 file.\n"
            f"Extract it with:\n"
            f"  python -c \"\n"
            f"import zipfile, os, shutil\n"
            f"with zipfile.ZipFile('{path}') as z:\n"
            f"    t = next(n for n in z.namelist() if n.endswith('ASCAD_databases/ASCAD.h5'))\n"
            f"    z.extract(t, '.')\n"
            f"os.replace(t, '{path}')\n"
            f"shutil.rmtree(t.split('/')[0], ignore_errors=True)\n"
            f"\""
        )

    rng = np.random.default_rng(seed)

    with h5py.File(path, "r") as f:
        # Locate the right group (robust to slight naming differences)
        key_lower = split.lower()
        group_name = None
        for name in f.keys():
            if key_lower in name.lower():
                group_name = name
                break
        if group_name is None:
            group_name = list(f.keys())[0]
            print(
                f"Warning: could not find '{split}' group; using '{group_name}' instead."
            )

        grp = f[group_name]
        traces   = grp["traces"][:]
        metadata = grp["metadata"][:]

    if n_traces is not None and n_traces < len(traces):
        idx = np.sort(rng.choice(len(traces), n_traces, replace=False))
        traces   = traces[idx]
        metadata = metadata[idx]

    return traces.astype(np.float32), metadata


def extract_plaintexts_and_key(
    metadata: np.ndarray, target_byte: int
) -> tuple[np.ndarray, int, np.ndarray | None]:
    """
    Return (plaintext_bytes, correct_key_byte, masks_or_None) for *target_byte*.

    The key is assumed fixed across all attack traces (ASCAD fixed-key dataset).
    masks is a (N, 16) uint8 array when the 'masks' field is present, else None.
    """
    plaintexts = metadata["plaintext"][:, target_byte].astype(np.uint16)
    key_byte   = int(metadata["key"][0][target_byte])
    masks      = metadata["masks"] if "masks" in metadata.dtype.names else None
    return plaintexts, key_byte, masks


# ══════════════════════════════════════════════════════════════════════════════
# SHARED HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def all_hw_predictions(
    plaintexts: np.ndarray,
    masks_col: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute HW( SBox[p XOR k] ) for every key hypothesis k ∈ {0..255}.

    If *masks_col* is provided (a 1-D array of N mask bytes), the leakage
    model becomes HW( SBox[p XOR k] XOR r ), which is the correct model for
    a first-order boolean-masked implementation.

    Returns
    -------
    preds : uint8 array of shape (256, N)
    """
    N = len(plaintexts)
    preds = np.empty((256, N), dtype=np.uint8)
    for k in range(256):
        intermediate = AES_SBOX[plaintexts ^ k]
        if masks_col is not None:
            intermediate = intermediate ^ masks_col
        preds[k] = HW_TABLE[intermediate]
    return preds


def all_sbox_predictions(
    plaintexts: np.ndarray,
    masks_col: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute SBox[p XOR k] for every key hypothesis k ∈ {0..255}.

    If *masks_col* is provided the masked intermediate SBox[p XOR k] XOR r
    is returned instead.

    Returns
    -------
    preds : uint8 array of shape (256, N)
    """
    N = len(plaintexts)
    preds = np.empty((256, N), dtype=np.uint8)
    for k in range(256):
        intermediate = AES_SBOX[plaintexts ^ k]
        if masks_col is not None:
            intermediate = intermediate ^ masks_col
        preds[k] = intermediate
    return preds


def find_best_mask_byte(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    masks: np.ndarray,
) -> tuple[int, np.ndarray]:
    """
    Identify which mask byte column best explains the observed leakage.

    Runs a fast CPA scan: for each of the 16 mask byte columns, compute the
    maximum peak |ρ| achievable by any key hypothesis using the masked leakage
    model HW(SBox[p XOR k] XOR mask_j).  The column with the highest peak is
    the one applied to the target intermediate value.

    Uses at most 2 000 traces to keep the scan fast.

    Returns
    -------
    best_j    : int           — index into masks array (0–15)
    masks_col : uint8 (N,)    — the full-length mask column for that index
    """
    N_scan = min(len(traces), 2000)
    tr = traces[:N_scan].astype(np.float64)
    pt = plaintexts[:N_scan]
    mk = masks[:N_scan]

    tr_c = tr - tr.mean(axis=0)
    ts   = np.sqrt((tr_c ** 2).sum(axis=0)) + 1e-12

    best_j, best_peak = 0, -1.0
    for j in range(masks.shape[1]):
        preds = np.array(
            [HW_TABLE[AES_SBOX[pt ^ k] ^ mk[:, j]] for k in range(256)],
            dtype=np.float64,
        )
        pc   = preds - preds.mean(axis=1, keepdims=True)
        ps   = np.sqrt((pc ** 2).sum(axis=1, keepdims=True)) + 1e-12
        peak = np.abs((pc @ tr_c) / (ps * ts)).max()
        if peak > best_peak:
            best_peak = peak
            best_j    = j

    print(f"  Mask byte auto-detected: index {best_j}  (peak |ρ| = {best_peak:.3f})")
    return best_j, masks[:, best_j].copy()


def key_rank(scores: np.ndarray, correct_key: int, higher_is_better: bool = True) -> int:
    """
    Position of *correct_key* in the score-sorted list (0 = attack succeeded).
    """
    order = np.argsort(scores)[::-1] if higher_is_better else np.argsort(scores)
    return int(np.where(order == correct_key)[0][0])


def rank_evolution(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    correct_key: int,
    attack_fn,
    step: int = 100,
    higher_is_better: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate key rank at every *step* traces up to the full set.

    Returns (steps_array, ranks_array).
    """
    n = len(traces)
    steps = list(range(step, n + 1, step))
    if not steps or steps[-1] != n:
        steps.append(n)
    ranks = []
    for s in steps:
        sc = attack_fn(traces[:s], plaintexts[:s])
        if isinstance(sc, tuple):   # some attacks return (scores, extras)
            sc = sc[0]
        ranks.append(key_rank(sc, correct_key, higher_is_better))
    return np.array(steps), np.array(ranks)


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 1 — SINGLE-BIT DPA
# ══════════════════════════════════════════════════════════════════════════════

def dpa_single_bit(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    bit_position: int = 0,
    masks_col: np.ndarray | None = None,
) -> np.ndarray:
    """
    Classic single-bit Differential Power Analysis (Kocher 1999).

    For every key hypothesis k:
      1. Predict target bit  b  = bit[bit_position] of SBox[p XOR k] (XOR mask
         if masks_col is given, to account for boolean masking).
      2. Partition traces into set S0 (b=0) and S1 (b=1).
      3. DPA curve  Δ(t) = mean(S1, t) − mean(S0, t).
      4. Score = max_t |Δ(t)|.

    Returns
    -------
    scores : float64 (256,) — higher means more likely correct.
    """
    scores = np.zeros(256)
    for k in range(256):
        intermediate = AES_SBOX[plaintexts ^ k]
        if masks_col is not None:
            intermediate = intermediate ^ masks_col
        bits = (intermediate >> bit_position) & 1
        m0 = traces[bits == 0]
        m1 = traces[bits == 1]
        if len(m0) < 2 or len(m1) < 2:
            continue
        delta = m1.mean(axis=0) - m0.mean(axis=0)
        scores[k] = np.max(np.abs(delta))
    return scores


def dpa_single_bit_curve(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    correct_key: int,
    bit_position: int = 0,
) -> np.ndarray:
    """DPA differential curve for a specific key hypothesis (for plotting)."""
    bits = (AES_SBOX[plaintexts ^ correct_key] >> bit_position) & 1
    return traces[bits == 1].mean(axis=0) - traces[bits == 0].mean(axis=0)


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 2 — MULTI-BIT DPA  (Hamming-Weight model)
# ══════════════════════════════════════════════════════════════════════════════

def dpa_multi_bit(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    masks_col: np.ndarray | None = None,
) -> np.ndarray:
    """
    Multi-bit DPA using Hamming Weight as leakage proxy.

    Compares extreme-HW groups (≤2 vs ≥6) for maximum contrast.  Falls back to
    median split when the extreme groups are too small.  When masks_col is given
    the intermediate is SBox[p XOR k] XOR mask (masked leakage model).

    Returns
    -------
    scores : float64 (256,) — higher means more likely correct.
    """
    scores = np.zeros(256)
    for k in range(256):
        intermediate = AES_SBOX[plaintexts ^ k]
        if masks_col is not None:
            intermediate = intermediate ^ masks_col
        hw_vals = HW_TABLE[intermediate]
        lo = hw_vals <= 2
        hi = hw_vals >= 6
        if lo.sum() < 2 or hi.sum() < 2:
            med = np.median(hw_vals)
            lo  = hw_vals < med
            hi  = hw_vals > med
        if lo.sum() < 2 or hi.sum() < 2:
            continue
        delta = traces[hi].mean(axis=0) - traces[lo].mean(axis=0)
        scores[k] = np.max(np.abs(delta))
    return scores


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 3 — CPA  (Pearson Correlation Power Analysis)
# ══════════════════════════════════════════════════════════════════════════════

def cpa(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    masks_col: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Correlation Power Analysis (Brier et al., CHES 2004).

    For each key hypothesis k:
      ρ(k, t) = Pearson( HW( SBox[p XOR k] [XOR mask] ), power[t] )  ∀ trace
      score(k) = max_t |ρ(k, t)|

    When masks_col is given the masked leakage model HW(SBox[p XOR k] XOR r)
    is used instead of the plain HW model.

    Fully vectorised: all 256 hypotheses processed as a single matrix multiply.

    Returns
    -------
    scores       : float64 (256,)
    correlations : float64 (256, T) — full correlation traces (for plotting)
    """
    N, T = traces.shape
    preds = all_hw_predictions(plaintexts, masks_col).astype(np.float64)   # (256, N)

    traces_c = traces.astype(np.float64) - traces.mean(axis=0)  # (N, T)
    preds_c  = preds - preds.mean(axis=1, keepdims=True)        # (256, N)

    numerator   = preds_c @ traces_c                             # (256, T)
    preds_std   = np.sqrt((preds_c ** 2).sum(axis=1))           # (256,)
    traces_std  = np.sqrt((traces_c ** 2).sum(axis=0))          # (T,)
    denominator = np.outer(preds_std, traces_std)                # (256, T)
    denominator = np.where(denominator == 0, 1e-12, denominator)

    correlations = numerator / denominator                       # (256, T)
    scores       = np.max(np.abs(correlations), axis=1)         # (256,)

    return scores, correlations


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 4 — MIA  (Mutual Information Analysis)
# ══════════════════════════════════════════════════════════════════════════════

def _mi_histogram(x: np.ndarray, y: np.ndarray, n_bins: int = 9) -> float:
    """
    Estimate I(X ; Y) via joint 2-D histogram.

    x : discrete integer predictions (HW ∈ 0..8)
    y : continuous power sample
    """
    y_min, y_max = y.min(), y.max()
    if y_max == y_min:
        return 0.0

    edges  = np.linspace(y_min, y_max, n_bins + 1)
    y_disc = np.digitize(y, edges[1:-1])                        # 0..n_bins-1
    x_max  = int(x.max()) + 1

    joint  = np.zeros((x_max, n_bins), dtype=np.float64)
    np.add.at(joint, (x, y_disc), 1.0 / len(x))

    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    safe = (joint > 0) & (px > 0) & (py > 0)
    mi   = float(np.sum(joint[safe] * np.log2(joint[safe] / (px * py)[safe])))
    return max(mi, 0.0)


def mia(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    n_bins: int = 9,
    poi_step: int = 5,
    masks_col: np.ndarray | None = None,
) -> np.ndarray:
    """
    Mutual Information Analysis (Gierlichs et al., CHES 2008).

    For each key hypothesis k:
      MI(k, t) = I( HW(SBox[p XOR k] [XOR mask]) ; power[t] )
      score(k) = max over subsampled time axis

    When masks_col is given the masked leakage model HW(SBox[p XOR k] XOR r)
    is used instead of the plain HW model.

    poi_step controls subsampling of the time axis for speed (higher = faster).

    Returns
    -------
    scores : float64 (256,)
    """
    N, T = traces.shape
    t_idx   = np.arange(0, T, poi_step)
    tr_sub  = traces[:, t_idx]
    T_sub   = len(t_idx)

    print(f"    MIA: {T_sub} time points × 256 hypotheses (poi_step={poi_step})")
    scores = np.zeros(256)

    for k in range(256):
        intermediate = AES_SBOX[plaintexts ^ k]
        if masks_col is not None:
            intermediate = intermediate ^ masks_col
        hw_pred = HW_TABLE[intermediate]
        mi_vals = np.array([_mi_histogram(hw_pred, tr_sub[:, t], n_bins) for t in range(T_sub)])
        scores[k] = mi_vals.max()
        if k % 32 == 0:
            print(f"      {k:3d}/256 …", end="\r")

    print("    MIA: done.           ")
    return scores


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 5 — LRA  (Linear Regression Attack)
# ══════════════════════════════════════════════════════════════════════════════

def lra(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    masks_col: np.ndarray | None = None,
) -> np.ndarray:
    """
    Linear Regression Attack (Schindler et al., CHES 2005).

    For each hypothesis k:
      Model: power[t] = α·HW(SBox[p XOR k] [XOR mask]) + β
      Score = Σ_t R²(k,t)   (total explained variance)

    When masks_col is given the masked leakage model HW(SBox[p XOR k] XOR r)
    is used instead of the plain HW model.

    Note: R²(k,t) = ρ(k,t)² so this is mathematically equivalent to CPA
    but uses a different distinguisher (sum-R² instead of max-|ρ|).

    Returns
    -------
    scores : float64 (256,)
    """
    N, T    = traces.shape
    preds   = all_hw_predictions(plaintexts, masks_col).astype(np.float64)   # (256, N)

    traces_c = traces.astype(np.float64) - traces.mean(axis=0)
    preds_c  = preds - preds.mean(axis=1, keepdims=True)

    numerator   = (preds_c @ traces_c) ** 2                       # (256, T)
    preds_ss    = (preds_c ** 2).sum(axis=1, keepdims=True)       # (256, 1)
    traces_ss   = (traces_c ** 2).sum(axis=0, keepdims=True)      # (1, T)
    denominator = preds_ss * traces_ss
    denominator = np.where(denominator == 0, 1e-12, denominator)

    r2_all = numerator / denominator                               # (256, T)
    return r2_all.sum(axis=1)                                      # (256,)


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 6 — POLYNOMIAL LRA  (non-linear regression)
# ══════════════════════════════════════════════════════════════════════════════

def poly_lra(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    degree: int = 2,
    masks_col: np.ndarray | None = None,
) -> np.ndarray:
    """
    Polynomial (non-linear) Regression Attack.

    Feature representation
    ----------------------
    Instead of just HW(SBox[p XOR k]), we decompose SBox[p XOR k] (XOR mask
    when masks_col is given) into its 8 individual bits and compute polynomial
    feature interactions up to *degree*.

    This gives the model the ability to capture:
      - Individual bit leakages  (degree 1  →  8 features)
      - Bit-pair interactions    (degree 2  →  8+28 = 36 features)
      - Higher-order couplings   (degree ≥3 →  even more features)

    Going beyond HW captures leakage that depends on *which* bits are set, not
    just *how many* — a genuine non-linear extension of the standard HW model.

    Score = Σ_t  max(0, R²(k,t))   (total positive explained variance).

    Returns
    -------
    scores : float64 (256,)
    """
    if not HAS_SKLEARN:
        print("  scikit-learn required for poly_lra — skipping.")
        return np.zeros(256)

    N, T = traces.shape
    poly = PolynomialFeatures(degree=degree, include_bias=True)

    print(f"    PolyLRA (degree={degree}): building bit-decomposition features …")
    scores = np.zeros(256)
    traces_f = traces.astype(np.float64)
    SS_tot   = ((traces_f - traces_f.mean(axis=0)) ** 2).sum(axis=0) + 1e-12  # (T,)

    for k in range(256):
        # 8-bit decomposition of intermediate value → (N, 8) binary matrix
        sbox_val = AES_SBOX[plaintexts ^ k]
        if masks_col is not None:
            sbox_val = sbox_val ^ masks_col
        sbox_val = sbox_val.astype(np.int32)                             # (N,)
        bits = ((sbox_val[:, None] >> np.arange(8)) & 1).astype(np.float32)  # (N,8)

        # Polynomial features
        X = poly.fit_transform(bits)                                      # (N, F)
        F = X.shape[1]

        # Normal equations with Tikhonov regularisation
        XtX = X.T @ X                                                     # (F, F)
        XtY = X.T @ traces_f                                              # (F, T)
        reg = 1e-4 * np.eye(F)
        try:
            beta  = np.linalg.solve(XtX + reg, XtY)                      # (F, T)
        except np.linalg.LinAlgError:
            scores[k] = 0.0
            continue

        Y_hat  = X @ beta                                                 # (N, T)
        SS_res = ((traces_f - Y_hat) ** 2).sum(axis=0)                   # (T,)
        r2     = 1.0 - SS_res / SS_tot                                   # (T,)
        scores[k] = np.maximum(r2, 0.0).sum()

        if k % 32 == 0:
            print(f"      {k:3d}/256 …", end="\r")

    print("    PolyLRA: done.           ")
    return scores


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 7 — UNSUPERVISED PCA
# ══════════════════════════════════════════════════════════════════════════════

def unsup_pca(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    n_components: int = 20,
    masks_col: np.ndarray | None = None,
) -> np.ndarray:
    """
    Unsupervised PCA-based Side-Channel Attack.

    The leakage signal occupies a low-dimensional subspace of the trace space.
    PCA finds the directions of maximum variance — without any key labels.

    For each hypothesis k, we measure how strongly the HW predictions correlate
    with projections onto those principal directions.  When masks_col is given
    the masked leakage model HW(SBox[p XOR k] XOR r) is used.

    Score = max absolute Pearson correlation over all top-*n_components* PCs.

    Returns
    -------
    scores : float64 (256,)
    """
    if not HAS_SKLEARN:
        print("  scikit-learn required for unsup_pca — skipping.")
        return np.zeros(256)

    N, T = traces.shape
    nc = min(n_components, N - 1, T)

    print(f"    PCA: fitting {nc} components on {N}×{T} matrix …")
    pca  = PCA(n_components=nc, random_state=42)
    proj = pca.fit_transform(traces)                        # (N, nc)
    var_explained = pca.explained_variance_ratio_.cumsum()
    print(f"    Top {nc} PCs explain {100*var_explained[-1]:.1f}% of variance.")

    preds = all_hw_predictions(plaintexts, masks_col).astype(np.float64)   # (256, N)
    scores = np.zeros(256)

    for k in range(256):
        # Pearson correlation of each PC projection with HW predictions
        corrs = np.abs(np.corrcoef(proj.T, preds[k])[:-1, -1])  # (nc,)
        scores[k] = corrs.max()

    return scores


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 8 — UNSUPERVISED K-MEANS
# ══════════════════════════════════════════════════════════════════════════════

def unsup_kmeans(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    n_clusters: int = 9,
    masks_col: np.ndarray | None = None,
) -> np.ndarray:
    """
    Unsupervised K-Means Side-Channel Attack.

    Traces from encryptions with the same HW of the intermediate value should
    exhibit similar power profiles and cluster together.

    Steps:
      1. PCA-reduce traces (50 components) for K-Means efficiency.
      2. Cluster into *n_clusters* groups (9 matches HW 0..8 for AES byte).
      3. For each key hypothesis, compute the Normalised Mutual Information
         (NMI) between cluster assignments and predicted HW values.
         The correct key maximises NMI.

    When masks_col is given the masked leakage model HW(SBox[p XOR k] XOR r)
    is used for the NMI computation.

    Returns
    -------
    scores : float64 (256,)  NMI in [0, 1], higher = better.
    """
    if not HAS_SKLEARN:
        print("  scikit-learn required for unsup_kmeans — skipping.")
        return np.zeros(256)

    N, T = traces.shape
    nc   = min(50, N - 1, T)

    pca   = PCA(n_components=nc, random_state=42)
    t_pca = pca.fit_transform(traces)

    print(f"    K-Means: {N} traces → {n_clusters} clusters …")
    km     = KMeans(n_clusters=n_clusters, n_init=15, random_state=42, max_iter=500)
    labels = km.fit_predict(t_pca)

    scores = np.zeros(256)
    for k in range(256):
        intermediate = AES_SBOX[plaintexts ^ k]
        if masks_col is not None:
            intermediate = intermediate ^ masks_col
        hw_pred = HW_TABLE[intermediate]
        scores[k] = normalized_mutual_info_score(labels, hw_pred)

    return scores


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 9 — MASKED CPA  (uses mask stored in ASCAD metadata)
# ══════════════════════════════════════════════════════════════════════════════

def masked_cpa(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    masks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Masked CPA — CPA with the correct leakage model for a boolean-masked device.

    On a first-order boolean-masked AES implementation the device computes:
        masked_intermediate = SBox(p XOR k) XOR r
    where r is a fresh random mask byte per trace.  The power consumption leaks
    from this masked value, so the correct prediction is:
        HW( SBox(p XOR k) XOR r )

    In a real black-box attack the mask r is secret.  ASCAD stores it in the
    metadata as a research convenience.  This attack uses it directly to show
    the theoretical maximum performance of CPA against this device.

    The function tries every mask byte stored in metadata and keeps the one that
    produces the highest correlation for any key hypothesis (the mask byte whose
    leakage point coincides with the trace window).

    Returns
    -------
    scores       : float64 (256,)
    correlations : float64 (256, T)
    """
    N, T = traces.shape
    n_mask_bytes = masks.shape[1]

    best_scores = np.zeros(256)
    best_corrs  = np.zeros((256, T))
    best_j      = 0

    traces_c = traces.astype(np.float64) - traces.mean(axis=0)
    ts       = np.sqrt((traces_c ** 2).sum(axis=0, keepdims=True)) + 1e-12  # (1, T)

    for j in range(n_mask_bytes):
        preds = np.array(
            [HW_TABLE[AES_SBOX[plaintexts ^ k] ^ masks[:, j]] for k in range(256)],
            dtype=np.float64,
        )                                                                     # (256, N)
        preds_c = preds - preds.mean(axis=1, keepdims=True)
        ps      = np.sqrt((preds_c ** 2).sum(axis=1, keepdims=True)) + 1e-12  # (256,1)
        corrs   = (preds_c @ traces_c) / (ps * ts)                            # (256, T)
        scores  = np.abs(corrs).max(axis=1)                                   # (256,)

        if scores.max() > best_scores.max():
            best_scores = scores
            best_corrs  = corrs
            best_j      = j

    print(f"    Masked CPA: best mask byte index = {best_j}")
    return best_scores, best_corrs


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 10 — SECOND-ORDER CPA  (no mask knowledge needed)
# ══════════════════════════════════════════════════════════════════════════════

def second_order_cpa(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    masks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Second-Order CPA — defeats first-order boolean masking without knowing r.

    Principle
    ---------
    Boolean masking splits the secret into two shares that each leak at a
    *different* time point in the trace:
      - t_mask : where the mask r is loaded/computed  → leaks HW(r)
      - t_sbox : where SBox(p XOR k) XOR r is computed → leaks HW(SBox(p XOR k) XOR r)

    The centered product of both leakages is:
        L_combined(i) = (L(i, t_mask) − μ_mask) × (L(i, t_sbox) − μ_sbox)

    Its expectation over the random mask r is proportional to HW(SBox(p XOR k)),
    allowing standard CPA to recover the key.

    Implementation
    --------------
    1. Find t_mask automatically: try all mask bytes stored in metadata, pick
       the one with the highest max |Pearson ρ| with the traces.
    2. Compute combined(t) = centred(L(t_mask)) × centred(L(t))  for all t.
    3. Run standard CPA on combined traces vs HW(SBox(p XOR k)).

    Note: masks from metadata are used only in step 1 to *locate* t_mask — the
    actual attack in steps 2–3 uses no mask knowledge.

    Returns
    -------
    scores       : float64 (256,)
    correlations : float64 (256, T)  correlation of combined traces
    """
    N, T       = traces.shape
    traces_c   = traces.astype(np.float64) - traces.mean(axis=0)  # (N, T)

    # ── Step 1: locate the mask leakage time point ────────────────────────────
    best_mask_corr = -1.0
    t_mask         = 0

    for j in range(masks.shape[1]):
        mask_hw  = HW_TABLE[masks[:, j]].astype(np.float64)
        mask_c   = mask_hw - mask_hw.mean()
        mask_std = np.sqrt((mask_c ** 2).sum()) + 1e-12
        t_stds   = np.sqrt((traces_c ** 2).sum(axis=0)) + 1e-12
        corrs_j  = np.abs((mask_c @ traces_c) / (mask_std * t_stds))
        peak     = corrs_j.max()
        if peak > best_mask_corr:
            best_mask_corr = peak
            t_mask         = int(corrs_j.argmax())

    print(
        f"    2nd-order CPA: mask leakage at sample {t_mask}"
        f"  (max |ρ| = {best_mask_corr:.3f})"
    )

    # ── Step 2: centered-product second-order combination ─────────────────────
    l_mask   = traces_c[:, t_mask]                   # (N,) — already centred
    combined = l_mask[:, None] * traces_c             # (N, T)
    combined -= combined.mean(axis=0)                 # centre each time point

    # ── Step 3: standard CPA on combined traces ───────────────────────────────
    preds   = all_hw_predictions(plaintexts).astype(np.float64)   # (256, N)
    preds_c = preds - preds.mean(axis=1, keepdims=True)
    ps      = np.sqrt((preds_c ** 2).sum(axis=1, keepdims=True)) + 1e-12
    cs      = np.sqrt((combined ** 2).sum(axis=0, keepdims=True)) + 1e-12

    correlations = (preds_c @ combined) / (ps * cs)               # (256, T)
    scores       = np.abs(correlations).max(axis=1)                # (256,)

    return scores, correlations


# ══════════════════════════════════════════════════════════════════════════════
# ATTACK 11 — SECOND-ORDER POLY CPA  (non-linear combination + prediction)
# ══════════════════════════════════════════════════════════════════════════════

# Supported combination functions
SO_COMBINATIONS = ("product", "abs_diff", "sq_diff")


def _so_combine(
    traces_c: np.ndarray,
    t_mask: int,
    combination: str,
) -> np.ndarray:
    """
    Build the N×T matrix of second-order combined leakages.

    combination
    -----------
    'product'   Centred product  (L₁−μ₁)(L₂−μ₂)           — standard 2nd order
    'abs_diff'  Absolute difference |L₁_norm − L₂_norm|    — L¹ combination
    'sq_diff'   Squared difference  (L₁_norm − L₂_norm)²   — L² combination

    For abs_diff / sq_diff both leakage vectors are normalised to unit variance
    so their amplitudes are comparable before subtraction.
    """
    l_mask = traces_c[:, t_mask]          # (N,) — already centred

    if combination == "product":
        combined = l_mask[:, None] * traces_c      # (N, T)

    elif combination in ("abs_diff", "sq_diff"):
        eps       = 1e-12
        l_std     = np.std(l_mask) + eps
        t_stds    = np.std(traces_c, axis=0) + eps
        l_norm    = (l_mask / l_std)[:, None]      # (N, 1)
        t_norm    = traces_c / t_stds              # (N, T)
        diff      = l_norm - t_norm                # (N, T)
        combined  = np.abs(diff) if combination == "abs_diff" else diff ** 2

    else:
        raise ValueError(f"Unknown combination: {combination!r}. "
                         f"Choose from {SO_COMBINATIONS}")

    combined -= combined.mean(axis=0)              # centre each time point
    return combined                                # (N, T)


def so_poly_cpa(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    masks: np.ndarray,
    degree: int = 2,
    combination: str = "product",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Second-Order CPA with non-linear combination and/or non-linear leakage model.

    Two independent axes of non-linearity
    --------------------------------------
    1. Combination function (--so_combination):
         'product'  — centred product  (L₁−μ₁)(L₂−μ₂)       [standard]
         'abs_diff' — |L₁_norm − L₂_norm|                    [L¹ norm]
         'sq_diff'  — (L₁_norm − L₂_norm)²                   [L² norm]
       abs/sq_diff are useful when the two leakage shares have equal but
       opposite amplitude, e.g. complementary logic styles.

    2. Prediction model degree (--so_degree):
         1 — HW(SBox(p⊕k))                                   [standard CPA]
         2 — polynomial degree-2 features of the 8 SBox bits  [quadratic]
         3+ — higher-order bit interactions

       After masking cancellation the combined signal E[(L₁−μ₁)(L₂−μ₂)] is
       a non-trivial function of the 8 bits of SBox(p⊕k), not simply its HW.
       A polynomial bit model regresses out more of that function and can give
       higher scores and a lower key rank than the linear HW model alone.

    When degree == 1, this is identical to second_order_cpa with the chosen
    combination function (useful as a sanity check).

    Returns
    -------
    scores       : float64 (256,)
    correlations : float64 (256, T)  — HW-based correlations (for plotting)
    """
    if degree > 1 and not HAS_SKLEARN:
        print("  scikit-learn required for degree > 1 — falling back to degree 1.")
        degree = 1

    N, T       = traces.shape
    traces_c   = traces.astype(np.float64) - traces.mean(axis=0)

    # ── Step 1: locate mask leakage time point ────────────────────────────────
    best_corr = -1.0
    t_mask    = 0
    for j in range(masks.shape[1]):
        mhw   = HW_TABLE[masks[:, j]].astype(np.float64)
        mc    = mhw - mhw.mean()
        mstd  = np.sqrt((mc ** 2).sum()) + 1e-12
        tstds = np.sqrt((traces_c ** 2).sum(axis=0)) + 1e-12
        peak  = np.abs((mc @ traces_c) / (mstd * tstds)).max()
        if peak > best_corr:
            best_corr = peak
            t_mask    = int(np.abs((mc @ traces_c) / (mstd * tstds)).argmax())

    print(
        f"    SO-Poly CPA (degree={degree}, combination={combination!r}): "
        f"mask leaks at sample {t_mask}  (|ρ|={best_corr:.3f})"
    )

    # ── Step 2: second-order combination ─────────────────────────────────────
    combined = _so_combine(traces_c, t_mask, combination)   # (N, T)

    # ── Step 3a: degree-1 branch — standard CPA on combined traces ───────────
    if degree == 1:
        preds   = all_hw_predictions(plaintexts).astype(np.float64)   # (256, N)
        preds_c = preds - preds.mean(axis=1, keepdims=True)
        ps      = np.sqrt((preds_c ** 2).sum(axis=1, keepdims=True)) + 1e-12
        cs      = np.sqrt((combined ** 2).sum(axis=0, keepdims=True)) + 1e-12
        correlations = (preds_c @ combined) / (ps * cs)               # (256, T)
        scores       = np.abs(correlations).max(axis=1)
        return scores, correlations

    # ── Step 3b: degree > 1 — polynomial regression on combined traces ───────
    poly   = PolynomialFeatures(degree=degree, include_bias=True)
    scores = np.zeros(256)
    SS_tot = ((combined - combined.mean(axis=0)) ** 2).sum(axis=0) + 1e-12  # (T,)

    for k in range(256):
        sbox_val = AES_SBOX[plaintexts ^ k].astype(np.int32)
        bits     = ((sbox_val[:, None] >> np.arange(8)) & 1).astype(np.float32)  # (N,8)
        X        = poly.fit_transform(bits)                                        # (N, F)
        F        = X.shape[1]
        XtX      = X.T @ X                                                         # (F, F)
        XtY      = X.T @ combined                                                  # (F, T)
        reg      = 1e-4 * np.eye(F)
        try:
            beta = np.linalg.solve(XtX + reg, XtY)                                # (F, T)
        except np.linalg.LinAlgError:
            continue
        Y_hat  = X @ beta                                                          # (N, T)
        SS_res = ((combined - Y_hat) ** 2).sum(axis=0)                            # (T,)
        scores[k] = np.maximum(1.0 - SS_res / SS_tot, 0.0).sum()

        if k % 32 == 0:
            print(f"      {k:3d}/256 …", end="\r")

    print("    SO-Poly CPA: done.           ")

    # Compute HW-based correlations for the plot (best proxy available)
    preds   = all_hw_predictions(plaintexts).astype(np.float64)
    preds_c = preds - preds.mean(axis=1, keepdims=True)
    ps      = np.sqrt((preds_c ** 2).sum(axis=1, keepdims=True)) + 1e-12
    cs      = np.sqrt((combined ** 2).sum(axis=0, keepdims=True)) + 1e-12
    correlations = (preds_c @ combined) / (ps * cs)                               # (256, T)

    return scores, correlations


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS — DISPLAY
# ══════════════════════════════════════════════════════════════════════════════

_LINE = "─" * 60
_DLINE = "═" * 78


def display_single_result(
    attack_label: str,
    scores: np.ndarray,
    correct_key: int,
    n_traces: int,
    elapsed: float,
) -> int:
    """Pretty-print results for one attack. Returns key rank."""
    rank = key_rank(scores, correct_key)
    top  = np.argsort(scores)[::-1][:10]

    print()
    print("┌" + "─" * 58 + "┐")
    print(f"│  ATTACK : {attack_label:<47}│")
    print(f"│  Traces : {n_traces:<10}  Time: {elapsed:6.2f}s            │")
    print("├" + "─" * 58 + "┤")
    print(f"│  Correct key byte : 0x{correct_key:02X}  ({correct_key:3d})              │")
    print(f"│  Correct key score: {scores[correct_key]:12.6f}                │")
    print(f"│  Key rank         : {rank:<5}                           │")

    if rank == 0:
        result_line = "  ✔  SUCCESS — correct key is ranked #1!        "
    elif rank <= 5:
        result_line = f"  ~  CLOSE   — correct key is in top {rank + 1:2d}         "
    else:
        result_line = f"  ✘  FAILED  — rank {rank:3d} (need more traces)    "

    print(f"│{result_line}│")
    print("├" + "─" * 58 + "┤")
    print(f"│  {'Rank':<5} {'Key':>6}   {'Score':>14}   {'':12}│")
    print("│" + "─" * 58 + "│")
    for i, k in enumerate(top):
        marker = " ◄ correct" if k == correct_key else "          "
        print(f"│  {i:<5} 0x{k:02X}  {scores[k]:>14.6f}  {marker}│")
    print("└" + "─" * 58 + "┘")
    print()
    return rank


def print_comparison_table(results: dict, correct_key: int) -> None:
    """Print a summary table for all attacks run."""
    print()
    print("╔" + _DLINE + "╗")
    print("║" + "  SIDE-CHANNEL ATTACK COMPARISON".center(78) + "║")
    print("╠" + _DLINE + "╣")
    print(f"║  Correct key byte: 0x{correct_key:02X}  ({correct_key})".ljust(79) + "║")
    print("╠" + _DLINE + "╣")
    hdr = f"║  {'Attack':<24} {'Rank':>6}  {'Time(s)':>8}  {'Score_correct':>14}  {'Result':<14}║"
    print(hdr)
    print("╠" + _DLINE + "╣")

    for label, res in results.items():
        r   = res["rank"]
        t   = res["time"]
        sc  = res["score_correct"]
        if r == 0:
            status = "✔ SUCCESS"
        elif r <= 5:
            status = f"~ rank {r}"
        else:
            status = f"✘ rank {r}"
        print(f"║  {label:<24} {r:>6}  {t:>8.2f}  {sc:>14.6f}  {status:<14}║")

    print("╚" + _DLINE + "╝")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_mpl() -> bool:
    if not HAS_MPL:
        print("  matplotlib not available — skipping plot.")
        return False
    return True


def plot_single_attack(
    attack_label: str,
    scores: np.ndarray,
    correct_key: int,
    correlations: np.ndarray | None,
    rank_evo: tuple | None,
    output_dir: str,
) -> None:
    if not _ensure_mpl():
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    has_corr  = correlations is not None
    has_evo   = rank_evo is not None
    n_cols_top = 3 if has_corr else 1
    n_rows = 2 if has_evo else 1

    fig = plt.figure(figsize=(6 * n_cols_top, 4.5 * n_rows))
    gs  = gridspec.GridSpec(n_rows, n_cols_top, figure=fig, hspace=0.35, wspace=0.35)

    # ── Score distribution ────────────────────────────────────────────────────
    ax_score = fig.add_subplot(gs[0, 0])
    ax_score.bar(range(256), scores, width=1.0, color="steelblue", alpha=0.65)
    ax_score.axvline(correct_key, color="red", linewidth=2, linestyle="--",
                     label=f"Correct key 0x{correct_key:02X}")
    ax_score.set_xlabel("Key hypothesis")
    ax_score.set_ylabel("Score")
    ax_score.set_title("Score distribution")
    ax_score.legend(fontsize=8)

    # ── Correlation traces ────────────────────────────────────────────────────
    if has_corr:
        ax_corr = fig.add_subplot(gs[0, 1:])
        T = correlations.shape[1]
        ta = np.arange(T)
        for k in range(256):
            if k != correct_key:
                ax_corr.plot(ta, np.abs(correlations[k]), color="lightgray",
                             linewidth=0.3, alpha=0.4, rasterized=True)
        ax_corr.plot(ta, np.abs(correlations[correct_key]), color="red",
                     linewidth=1.5, label=f"Correct key 0x{correct_key:02X}", zorder=5)
        ax_corr.set_xlabel("Time sample")
        ax_corr.set_ylabel("|Correlation|")
        ax_corr.set_title("Correlation traces (correct key highlighted)")
        ax_corr.legend(fontsize=8)

    # ── Rank evolution ────────────────────────────────────────────────────────
    if has_evo:
        steps, ranks = rank_evo
        ax_evo = fig.add_subplot(gs[1, :])
        ax_evo.semilogy(steps, ranks + 1, "b-o", markersize=3, label="Key rank + 1")
        ax_evo.axhline(1, color="red", linestyle="--", linewidth=1, label="Target rank 1")
        ax_evo.fill_between(steps, 1, ranks + 1, alpha=0.15, color="blue")
        ax_evo.set_xlabel("Number of traces")
        ax_evo.set_ylabel("Key rank (log scale)")
        ax_evo.set_title("Key rank vs. number of traces")
        ax_evo.set_ylim(0.5, 300)
        ax_evo.legend(fontsize=8)

    fig.suptitle(f"Side-Channel Analysis — {attack_label}", fontsize=12, fontweight="bold")
    slug = attack_label.lower().replace(" ", "_").replace("(", "").replace(")", "")
    out  = Path(output_dir) / f"{slug}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot → {out}")


def plot_comparison(results: dict, correct_key: int, output_dir: str) -> None:
    if not _ensure_mpl():
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    labels = list(results.keys())
    ranks  = [results[a]["rank"] for a in labels]
    times  = [results[a]["time"] for a in labels]
    scores_correct = [results[a]["score_correct"] for a in labels]
    all_scores_list = [results[a]["all_scores"] for a in labels]

    # Margin: (score_correct − best_wrong) / (|score_correct| + |best_wrong|)
    margins = []
    for sc, all_sc in zip(scores_correct, all_scores_list):
        sorted_sc = np.sort(all_sc)[::-1]
        best_wrong = sorted_sc[1] if sorted_sc[0] == sc else sorted_sc[0]
        denom = abs(sc) + abs(best_wrong) + 1e-12
        margins.append((sc - best_wrong) / denom)

    n = len(labels)
    rank_colors   = ["#2ecc71" if r == 0 else "#e67e22" if r <= 10 else "#e74c3c"
                     for r in ranks]
    margin_colors = ["#2ecc71" if m > 0 else "#e74c3c" for m in margins]

    fig, axes = plt.subplots(1, 3, figsize=(18, max(4, 0.5 * n + 2)))
    xs = np.arange(n)

    # ── Key rank ──────────────────────────────────────────────────────────────
    ax = axes[0]
    bars = ax.barh(xs, ranks, color=rank_colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="green", linestyle="--", linewidth=1)
    ax.set_yticks(xs)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Key rank  (0 = success)")
    ax.set_title("Key Rank by Attack")
    for bar, r in zip(bars, ranks):
        ax.text(r + 0.5, bar.get_y() + bar.get_height() / 2,
                str(r), va="center", fontsize=8)

    # ── Score margin ──────────────────────────────────────────────────────────
    ax = axes[1]
    ax.barh(xs, margins, color=margin_colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(xs)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Score margin  (positive = correct key leads)")
    ax.set_title("Correct Key Score Margin")

    # ── Time ──────────────────────────────────────────────────────────────────
    ax = axes[2]
    ax.barh(xs, times, color="steelblue", edgecolor="black", linewidth=0.5)
    ax.set_yticks(xs)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Wall-clock time  (s)")
    ax.set_title("Computational Cost")

    fig.suptitle(
        f"Attack Comparison  —  correct key: 0x{correct_key:02X}",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    out = Path(output_dir) / "comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Comparison plot → {out}")


# ══════════════════════════════════════════════════════════════════════════════
# DISPATCH
# ══════════════════════════════════════════════════════════════════════════════

ATTACKS = {
    "dpa_single"      : "Single-Bit DPA",
    "dpa_multi"       : "Multi-Bit DPA",
    "cpa"             : "CPA (Pearson)",
    "mia"             : "MIA (Mutual Info)",
    "lra"             : "Linear Regression",
    "poly_lra"        : "Polynomial LRA",
    "unsup_pca"       : "Unsupervised PCA",
    "unsup_kmeans"    : "Unsupervised K-Means",
    "masked_cpa"      : "Masked CPA",
    "second_order_cpa": "2nd-Order CPA",
    "so_poly_cpa"     : "2nd-Order Poly CPA",
    "compare"         : "Compare All",
}


def run_one(
    name: str,
    traces: np.ndarray,
    plaintexts: np.ndarray,
    correct_key: int,
    args,
    masks: np.ndarray | None = None,
    masks_col: np.ndarray | None = None,
) -> tuple[np.ndarray, int, float, np.ndarray | None]:
    """
    Run one attack.  Returns (scores, rank, elapsed_s, correlations_or_None).

    masks_col : pre-detected best mask byte column for first-order attacks.
                When provided, all first-order attacks use HW(SBox[p^k]^r).
    """
    t0 = time.perf_counter()
    correlations = None

    if name == "dpa_single":
        scores = dpa_single_bit(traces, plaintexts, bit_position=args.bit,
                                masks_col=masks_col)

    elif name == "dpa_multi":
        scores = dpa_multi_bit(traces, plaintexts, masks_col=masks_col)

    elif name == "cpa":
        scores, correlations = cpa(traces, plaintexts, masks_col=masks_col)

    elif name == "mia":
        scores = mia(traces, plaintexts, n_bins=args.mia_bins,
                     poi_step=args.poi_step, masks_col=masks_col)

    elif name == "lra":
        scores = lra(traces, plaintexts, masks_col=masks_col)

    elif name == "poly_lra":
        scores = poly_lra(traces, plaintexts, degree=args.poly_degree,
                          masks_col=masks_col)

    elif name == "unsup_pca":
        scores = unsup_pca(traces, plaintexts, n_components=args.pca_components,
                           masks_col=masks_col)

    elif name == "unsup_kmeans":
        scores = unsup_kmeans(traces, plaintexts, n_clusters=args.kmeans_clusters,
                              masks_col=masks_col)

    elif name in ("masked_cpa", "second_order_cpa", "so_poly_cpa"):
        if masks is None:
            print(f"  ✘  '{name}' requires mask metadata — not available in this dataset.")
            return np.zeros(256), 255, 0.0, None
        if name == "masked_cpa":
            scores, correlations = masked_cpa(traces, plaintexts, masks)
        elif name == "second_order_cpa":
            scores, correlations = second_order_cpa(traces, plaintexts, masks)
        else:
            scores, correlations = so_poly_cpa(
                traces, plaintexts, masks,
                degree=args.so_degree,
                combination=args.so_combination,
            )

    else:
        raise ValueError(f"Unknown attack: {name!r}")

    elapsed = time.perf_counter() - t0
    rank    = display_single_result(
        ATTACKS[name], scores, correct_key, len(traces), elapsed
    )

    if not args.no_plot:
        evo = None
        evo_candidates = ("cpa", "lra", "dpa_multi", "dpa_single",
                          "masked_cpa", "second_order_cpa", "so_poly_cpa")
        if args.rank_evolution and name in evo_candidates:
            print("  Computing rank evolution …")
            fn_map = {
                "cpa"             : lambda t, p: cpa(t, p, masks_col=masks_col)[0],
                "lra"             : lambda t, p: lra(t, p, masks_col=masks_col),
                "dpa_multi"       : lambda t, p: dpa_multi_bit(t, p, masks_col=masks_col),
                "dpa_single"      : lambda t, p: dpa_single_bit(t, p, args.bit,
                                                                 masks_col=masks_col),
                "masked_cpa"      : lambda t, p: masked_cpa(t, p, masks)[0],
                "second_order_cpa": lambda t, p: second_order_cpa(t, p, masks)[0],
                "so_poly_cpa"     : lambda t, p: so_poly_cpa(
                                        t, p, masks,
                                        degree=args.so_degree,
                                        combination=args.so_combination,
                                    )[0],
            }
            evo = rank_evolution(
                traces, plaintexts, correct_key,
                fn_map[name], step=max(100, len(traces) // 20),
            )
        plot_single_attack(
            ATTACKS[name], scores, correct_key,
            correlations, evo, args.output_dir,
        )

    return scores, rank, elapsed, correlations


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sca_attacks.py",
        description="ASCAD Side-Channel Attack Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
ATTACKS
  dpa_single       Single-bit DPA (Kocher 1999)
  dpa_multi        Multi-bit DPA, Hamming Weight model
  cpa              Correlation Power Analysis (Brier 2004)
  mia              Mutual Information Analysis (Gierlichs 2008)
  lra              Linear Regression Attack (Schindler 2005)
  poly_lra         Polynomial non-linear Regression Attack
  unsup_pca        Unsupervised PCA-based attack
  unsup_kmeans     Unsupervised K-Means attack
  masked_cpa       CPA with masked HW model (uses mask from metadata)
  second_order_cpa 2nd-order CPA — defeats masking without knowing the mask
  so_poly_cpa      2nd-order CPA with non-linear combination + polynomial model
  compare          Run every attack and display a comparison table

NOTE ON MASKING
  ASCAD uses first-order boolean masking: the device computes SBox(p XOR k) XOR r
  where r is a fresh random byte per trace.  Standard first-order attacks (cpa,
  dpa, lra, mia) target HW(SBox(p XOR k)) but actual power leaks from
  HW(SBox(p XOR k) XOR r), making them ineffective on this dataset.
  Use masked_cpa, second_order_cpa, or so_poly_cpa to recover the key.

QUICK START
  python sca_attacks.py --download
  python sca_attacks.py --attack second_order_cpa --n_traces 10000
  python sca_attacks.py --attack so_poly_cpa --so_degree 2 --n_traces 10000
  python sca_attacks.py --attack so_poly_cpa --so_degree 3 --so_combination abs_diff
  python sca_attacks.py --attack compare --n_traces 10000
""",
    )

    # ── Dataset ──────────────────────────────────────────────────────────────
    g = p.add_argument_group("Dataset")
    g.add_argument("--dataset",     default=DEFAULT_DATASET_PATH,
                   help=f"Path to ASCAD HDF5 file  (default: {DEFAULT_DATASET_PATH})")
    g.add_argument("--download",    action="store_true",
                   help="Download the ASCAD dataset then exit")
    g.add_argument("--download_to", default=DEFAULT_DATASET_PATH,
                   help="Destination for --download  (default: ASCAD.h5)")
    g.add_argument("--split",       default="Attack", choices=["Attack", "Profiling"],
                   help="HDF5 split to attack  (default: Attack)")

    # ── Attack ───────────────────────────────────────────────────────────────
    g = p.add_argument_group("Attack selection")
    g.add_argument("--attack",       default="cpa", choices=list(ATTACKS.keys()),
                   help="Attack algorithm  (default: cpa)")
    g.add_argument("--n_traces",     type=int, default=DEFAULT_N_TRACES,
                   help=f"Number of attack traces  (default: {DEFAULT_N_TRACES})")
    g.add_argument("--target_byte",  type=int, default=DEFAULT_TARGET_BYTE,
                   help=f"Target AES key byte index  (default: {DEFAULT_TARGET_BYTE})")

    # ── DPA options ───────────────────────────────────────────────────────────
    g = p.add_argument_group("DPA options")
    g.add_argument("--bit", type=int, default=0, choices=range(8),
                   help="Bit position for dpa_single  (default: 0)")

    # ── MIA options ───────────────────────────────────────────────────────────
    g = p.add_argument_group("MIA options")
    g.add_argument("--mia_bins",  type=int, default=9,
                   help="Histogram bins for MI estimation  (default: 9)")
    g.add_argument("--poi_step",  type=int, default=5,
                   help="Time-sample stride for MIA  (default: 5, higher = faster)")

    # ── Poly-LRA options ──────────────────────────────────────────────────────
    g = p.add_argument_group("Polynomial LRA options")
    g.add_argument("--poly_degree", type=int, default=2, choices=range(2, 7),
                   help="Polynomial degree  (default: 2, i.e. quadratic)")

    # ── Unsupervised options ──────────────────────────────────────────────────
    g = p.add_argument_group("Unsupervised attack options")
    g.add_argument("--pca_components",  type=int, default=20,
                   help="PCA components for unsup_pca  (default: 20)")
    g.add_argument("--kmeans_clusters", type=int, default=9,
                   help="K-Means clusters for unsup_kmeans  (default: 9)")

    # ── Second-order poly CPA options ─────────────────────────────────────────
    g = p.add_argument_group("Second-order polynomial CPA options (so_poly_cpa)")
    g.add_argument("--so_degree", type=int, default=2, choices=range(1, 7),
                   help="Polynomial degree for prediction model  "
                        "(1=HW/standard, 2=quadratic bits, default: 2)")
    g.add_argument("--so_combination", default="product",
                   choices=list(SO_COMBINATIONS),
                   help="Combination function for the two leakage shares  "
                        "(default: product)")

    # ── Output ────────────────────────────────────────────────────────────────
    g = p.add_argument_group("Output")
    g.add_argument("--output_dir",      default="sca_results",
                   help="Directory for saved plots  (default: sca_results)")
    g.add_argument("--no_plot",         action="store_true",
                   help="Disable plot generation")
    g.add_argument("--rank_evolution",  action="store_true",
                   help="Plot key rank vs. number of traces  (slower)")
    g.add_argument("--seed", type=int, default=42,
                   help="NumPy random seed  (default: 42)")

    return p


def banner() -> None:
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║         ASCAD Side-Channel Attack Suite v1.0             ║")
    print("║  Classical & unsupervised ML key-recovery from EM/power  ║")
    print("║  Dataset: ANSSI ASCAD (AES-128, ATMega, boolean masking) ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    np.random.seed(args.seed)

    # ── Download ──────────────────────────────────────────────────────────────
    if args.download:
        download_dataset(args.download_to)
        return

    banner()

    # ── Load dataset ──────────────────────────────────────────────────────────
    print(f"Dataset : {args.dataset}")
    print(f"Split   : {args.split}")
    print(f"Traces  : {args.n_traces}")
    print(f"Target  : key byte {args.target_byte}")
    print()

    traces, metadata = load_dataset(
        args.dataset, n_traces=args.n_traces, split=args.split, seed=args.seed
    )
    plaintexts, correct_key, masks = extract_plaintexts_and_key(metadata, args.target_byte)

    N, T = traces.shape
    print(f"Loaded {N} traces  ×  {T} samples/trace.")
    print(f"Correct key byte #{args.target_byte}: 0x{correct_key:02X}  ({correct_key})")
    if masks is not None:
        print(f"Mask metadata   : available ({masks.shape[1]} mask bytes per trace)")
    else:
        print(f"Mask metadata   : not available — masked_cpa / second_order_cpa disabled")
    print()

    # ── Auto-detect mask byte for first-order attacks ─────────────────────────
    masks_col: np.ndarray | None = None
    if masks is not None:
        print("  Auto-detecting best mask byte for first-order attacks …")
        _, masks_col = find_best_mask_byte(traces, plaintexts, masks)
        print()

    # ── Run attacks ───────────────────────────────────────────────────────────
    if args.attack == "compare":
        results   = {}
        attack_list = [a for a in ATTACKS if a != "compare"]

        for name in attack_list:
            label = ATTACKS[name]
            print(f"{'─'*62}")
            print(f"  ▶  {label}")
            print(f"{'─'*62}")
            try:
                scores, rank, elapsed, _ = run_one(
                    name, traces, plaintexts, correct_key, args,
                    masks=masks, masks_col=masks_col,
                )
                results[label] = {
                    "rank"          : rank,
                    "score_correct" : float(scores[correct_key]),
                    "score_best"    : float(scores.max()),
                    "all_scores"    : scores,
                    "time"          : elapsed,
                }
            except Exception as exc:
                print(f"  ✘  Error in '{label}': {exc}")
                results[label] = {
                    "rank"          : 255,
                    "score_correct" : 0.0,
                    "score_best"    : 0.0,
                    "all_scores"    : np.zeros(256),
                    "time"          : 0.0,
                }

        print_comparison_table(results, correct_key)

        if not args.no_plot:
            plot_comparison(results, correct_key, args.output_dir)

    else:
        scores, rank, elapsed, _ = run_one(
            args.attack, traces, plaintexts, correct_key, args,
            masks=masks, masks_col=masks_col,
        )
        print(f"  Elapsed: {elapsed:.2f} s")

    print()


if __name__ == "__main__":
    main()
