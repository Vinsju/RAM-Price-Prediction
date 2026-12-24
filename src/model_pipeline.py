#!/usr/bin/env python3
"""
Pipeline Pemodelan Harga RAM (32 GB DDR5) — Makalah IF2123 AlGeo
Metode: SSA (Hankel SVD) + TF-IDF / LSA (Truncated SVD) + Direct ARX (QR Teratur)

Seluruh inti aljabar linier ditulis langsung dengan NumPy (tanpa black-box pipeline)
agar transparan, mudah dibaca, dan selaras dengan Bab II–III makalah:
  1. TF-IDF smooth IDF (Pers. 13) + normalisasi L2 per dokumen minggu
  2. LSA / Truncated SVD (Pers. 10, 11, 14) -> vektor fitur narasi s_t
  3. SSA / matriks lintasan Hankel + SVD + rata-rata anti-diagonal (Pers. 9, 12)
  4. Direct multi-step ARX + z-score + augmentasi ridge (Pers. 17–18)
  5. Dekomposisi QR tereduksi (Householder) + substitusi mundur (Pers. 15–16)
  6. Backtesting expanding window (validasi 2025 -> kunci hiperparameter -> uji 2026)
  7. Analisis sensitivitas post-hoc, refit final (100% data), titik balik & skenario

Dependensi:
  pip install numpy pandas matplotlib

Contoh pemakaian:
  python src/model_pipeline.py
  python src/model_pipeline.py --fast            # tanpa grid search (cepat, pakai default)
  python src/model_pipeline.py --eta-rp 0.95     # pakai ambang energi SSA 95% alih-alih r_p tetap
  python src/model_pipeline.py --data data/dataset_mingguan.csv --outdir outputs
"""

from __future__ import annotations

import argparse
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Konfigurasi Default & Stopwords Bahasa Inggris (Mandiri tanpa NLTK)
# ---------------------------------------------------------------------------
DEFAULT_DATA_CANDIDATES = [
    Path("data/dataset_mingguan.csv"),
    Path("dataset_mingguan.csv"),
]

# Stopwords umum bahasa Inggris (istilah domain seperti ai, dram, ddr5, hbm tetap dijaga)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "for", "from", "get",
    "gets", "getting", "got", "had", "has", "have", "having", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "if", "in",
    "into", "is", "it", "its", "itself", "just", "like", "may", "me", "might",
    "more", "most", "much", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "s", "same", "she", "should", "so", "some", "such",
    "t", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "would", "you", "your",
    "yours", "yourself", "yourselves", "about", "after", "again", "against",
    "all", "also", "am", "any", "because", "before", "below", "between", "both",
    "during", "each", "even", "few", "further", "however", "made", "make",
    "many", "new", "next", "one", "per", "says", "said", "say", "see", "still",
    "take", "two", "use", "used", "using", "via", "way", "well", "yet",
    # Metadata khas postingan Hacker News
    "hn", "ask", "show", "tell", "video", "pdf", "thread", "post", "http",
    "https", "www", "com", "org", "net",
}

# Daftar istilah domain yang TIDAK boleh dipotong oleh lemmatizer sederhana
PROTECTED_TERMS = {
    "ddr5", "ddr4", "ddr3", "lpddr5", "lpddr5x", "lpddr4", "gddr6", "gddr7",
    "dram", "sdram", "hbm", "hbm2", "hbm2e", "hbm3", "hbm3e", "hbm4",
    "ram", "dimm", "udimm", "rdimm", "sodimm", "ecc", "nand", "ssd", "gpu",
    "cpu", "ai", "capex", "oversupply", "sk_hynix", "hynix", "micron",
    "samsung", "nvidia", "trendforce", "hyperscaler", "data_center",
    "memory", "crisis", "series", "business", "process", "loss", "less",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
NON_ALNUM_RE = re.compile(r"[^a-z0-9_\s]")
PURE_NUM_RE = re.compile(r"^\d+$")

# Teks skenario sintetis (Subbab III.F)
BEARISH_SCENARIO_DOC = (
    "AI bubble burst AI capex slowdown hyperscaler cut spending data center "
    "overbuild DRAM oversupply memory glut inventory correction DDR5 RAM "
    "prices drop fall crash weak demand excess capacity"
)
BULLISH_SCENARIO_DOC = (
    "AI shortage HBM3E sold out DRAM supply tight DDR5 RAM prices surge hike "
    "rally Micron SK Hynix Samsung shift wafer allocation to AI server memory "
    "data center capex boom"
)


# ---------------------------------------------------------------------------
# Struktur Konfigurasi Hiperparameter
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    L: int = 12                    # Panjang jendela Hankel SSA (minggu)
    r_p: Optional[int] = 3         # Jumlah komponen singular SSA (None -> pakai eta_rp)
    eta_rp: float = 0.95           # Ambang rasio energi SSA jika r_p is None
    k: int = 10                    # Dimensi subruang laten LSA
    q: int = 2                     # Orde lag harga (minggu)
    lam: float = 1.0               # Parameter regularisasi ridge (lambda)
    min_df: int = 2                # Frekuensi dokumen minimum TF-IDF


# ---------------------------------------------------------------------------
# BAGIAN 1: Prapemrosesan Teks & TF-IDF (Persamaan 13)
# ---------------------------------------------------------------------------
def simple_lemmatize(token: str) -> str:
    """Normalisasi bentuk jamak/imbuhan ringan tanpa merusak istilah teknis."""
    if token in PROTECTED_TERMS or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) >= 6:
        base = token[:-3]
        if base in {"pric", "ris", "surg", "hik", "mak", "tak", "shak", "wak", "bak"}:
            return base + "e"
        if len(base) >= 3 and base[-1] == base[-2]:
            return base[:-1]
        return base
    if token.endswith("es") and len(token) > 5 and token[-3] in "sxzho":
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 4:
        return token[:-1]
    return token


def preprocess_text(text: str) -> List[str]:
    """(a) lowercase, (b) hapus URL/simbol, (c) tokenisasi, (d) stopword, (e) lemma."""
    if not isinstance(text, str) or not text.strip():
        return []
    s = text.lower()
    s = URL_RE.sub(" ", s)
    # Jaga frasa domain penting agar bermakna utuh di TF-IDF
    s = re.sub(r"\bsk\s+hynix\b", "sk_hynix", s)
    s = re.sub(r"\bdata\s+cent(?:er|re)s?\b", "data_center", s)
    s = re.sub(r"\bso[\s-]dimms?\b", "sodimm", s)
    s = NON_ALNUM_RE.sub(" ", s)

    tokens: List[str] = []
    for raw in s.split():
        # Buang angka murni (termasuk tahun seperti 2025/2026) agar TF-IDF tidak bias ke waktu
        if len(raw) < 2 or PURE_NUM_RE.match(raw):
            continue
        if raw in STOPWORDS:
            continue
        tok = simple_lemmatize(raw)
        if tok in STOPWORDS or len(tok) < 2:
            continue
        tokens.append(tok)
    return tokens


class SmoothTfidfLSA:
    """
    Pembobotan Smooth TF-IDF (Pers. 13) + Truncated SVD / LSA (Pers. 10, 11, 14).
    Seluruh kamus kata, bobot IDF, dan basis U_k hanya dipelajari dari data latih.
    """

    def __init__(self, k: int = 10, min_df: int = 2) -> None:
        self.k = k
        self.min_df = min_df
        self.vocab_: List[str] = []
        self.word_to_idx_: Dict[str, int] = {}
        self.idf_: np.ndarray = np.empty(0)
        self.U_k_: np.ndarray = np.empty((0, 0))
        self.singular_values_: np.ndarray = np.empty(0)
        self.energy_ratios_: np.ndarray = np.empty(0)
        self.k_eff_: int = 0

    def _build_tfidf_matrix(
        self, tokenized_docs: Sequence[List[str]], fit: bool
    ) -> np.ndarray:
        n_docs = len(tokenized_docs)
        if fit:
            df_counts: Dict[str, int] = {}
            for toks in tokenized_docs:
                for w in set(toks):
                    df_counts[w] = df_counts.get(w, 0) + 1
            vocab = sorted(w for w, df in df_counts.items() if df >= self.min_df)
            if not vocab:
                vocab = sorted(df_counts.keys())
            self.vocab_ = vocab
            self.word_to_idx_ = {w: i for i, w in enumerate(vocab)}
            # Smooth IDF (Pers. 13): ln((1 + n) / (1 + df(w))) + 1
            self.idf_ = np.array(
                [math.log((1.0 + n_docs) / (1.0 + df_counts[w])) + 1.0 for w in vocab],
                dtype=float,
            )

        m = len(self.vocab_)
        B = np.zeros((m, n_docs), dtype=float)
        if m == 0:
            return B

        for j, toks in enumerate(tokenized_docs):
            if not toks:
                continue
            tf: Dict[int, int] = {}
            for w in toks:
                idx = self.word_to_idx_.get(w)
                if idx is not None:
                    tf[idx] = tf.get(idx, 0) + 1
            if not tf:
                continue
            for idx, cnt in tf.items():
                B[idx, j] = cnt * self.idf_[idx]
            # Normalisasi norma Euclidean per kolom dokumen (Pers. 2)
            norm = np.linalg.norm(B[:, j])
            if norm > 0:
                B[:, j] /= norm
        return B

    def fit_transform(self, docs: Sequence[str]) -> np.ndarray:
        tokenized = [preprocess_text(d) for d in docs]
        B = self._build_tfidf_matrix(tokenized, fit=True)
        m, n = B.shape
        if m == 0 or n == 0 or np.allclose(B, 0.0):
            self.k_eff_ = 0
            self.U_k_ = np.zeros((m, 0), dtype=float)
            self.singular_values_ = np.empty(0)
            self.energy_ratios_ = np.empty(0)
            return np.zeros((n, 0), dtype=float)

        U, S, _ = np.linalg.svd(B, full_matrices=False)
        total_energy = float(np.sum(S ** 2))
        self.singular_values_ = S
        self.energy_ratios_ = (
            np.cumsum(S ** 2) / total_energy if total_energy > 0 else np.zeros_like(S)
        )
        self.k_eff_ = min(self.k, len(S))
        self.U_k_ = U[:, : self.k_eff_]

        # Proyeksi laten (Pers. 14): s_t = U_k^T d_t -> matriks (n_docs, k_eff)
        return (self.U_k_.T @ B).T

    def transform_single(self, doc: str) -> np.ndarray:
        if self.k_eff_ == 0:
            return np.zeros(0, dtype=float)
        tokenized = [preprocess_text(doc)]
        d_col = self._build_tfidf_matrix(tokenized, fit=False)[:, 0]
        return self.U_k_.T @ d_col

    def top_terms_table(self, top_n: int = 8) -> pd.DataFrame:
        """Daftar kata dominan (bobot positif & negatif) pada tiap sumbu laten LSA."""
        rows = []
        vocab_arr = np.array(self.vocab_)
        total_energy = float(np.sum(self.singular_values_ ** 2))
        for axis in range(self.k_eff_):
            loadings = self.U_k_[:, axis]
            pos_idx = np.argsort(loadings)[::-1][:top_n]
            neg_idx = np.argsort(loadings)[:top_n]
            energy_pct = (
                (self.singular_values_[axis] ** 2) / total_energy * 100.0
                if total_energy > 0
                else 0.0
            )
            rows.append({
                "axis": f"LSA_{axis + 1}",
                "singular_value": round(float(self.singular_values_[axis]), 4),
                "variance_pct": round(float(energy_pct), 2),
                "top_pos_terms": ", ".join(
                    f"{vocab_arr[i]} ({loadings[i]:+.2f})" for i in pos_idx
                ),
                "top_neg_terms": ", ".join(
                    f"{vocab_arr[i]} ({loadings[i]:+.2f})" for i in neg_idx
                ),
            })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# BAGIAN 2: Singular Spectrum Analysis / SSA (Persamaan 9, 11, 12)
# ---------------------------------------------------------------------------
def build_hankel_matrix(y: np.ndarray, L: int) -> np.ndarray:
    """Bangun matriks lintasan Hankel H berukuran L x K dengan K = T - L + 1."""
    T = len(y)
    if L < 2 or L >= T:
        raise ValueError(f"Panjang jendela L={L} harus di antara 2 dan T-1 ({T - 1}).")
    K = T - L + 1
    H = np.empty((L, K), dtype=float)
    for j in range(K):
        H[:, j] = y[j : j + L]
    return H


def hankelize(H_rec: np.ndarray) -> np.ndarray:
    """Rata-rata anti-diagonal / Hankelization (Pers. 12) dari matriks L x K."""
    L, K = H_rec.shape
    T = L + K - 1
    sums = np.zeros(T, dtype=float)
    counts = np.zeros(T, dtype=float)
    for i in range(L):
        sums[i : i + K] += H_rec[i, :]
        counts[i : i + K] += 1.0
    return sums / counts


def ssa_denoise(
    y: np.ndarray,
    L: int = 12,
    r_p: Optional[int] = 3,
    eta_rp: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Dekomposisi SSA pada deret harga 1D.
    Catatan praktis: untuk deret harga yang selalu positif dan melonjak tajam,
    r_p=1 sering sudah menyerap >98% energi sehingga eta_rp=0.95 bisa terlalu
    agresif meratakan lonjakan. Default r_p=3 menangkap level + tren + kelengkungan.
    """
    H = build_hankel_matrix(y, L)
    U, S, Vt = np.linalg.svd(H, full_matrices=False)
    total_energy = float(np.sum(S ** 2))
    cum_energy = np.cumsum(S ** 2) / total_energy if total_energy > 0 else np.zeros_like(S)

    if r_p is None:
        idx_hit = int(np.searchsorted(cum_energy, eta_rp))
        r_used = min(idx_hit + 1, len(S))
    else:
        r_used = max(1, min(int(r_p), len(S)))

    H_rec = (U[:, :r_used] * S[:r_used]) @ Vt[:r_used, :]
    y_clean = hankelize(H_rec)
    return y_clean, S, cum_energy, r_used


# ---------------------------------------------------------------------------
# BAGIAN 3: Dekomposisi QR Tereduksi & Substitusi Mundur (Pers. 15–18)
# ---------------------------------------------------------------------------
def back_substitute(R: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Selesaikan sistem segitiga atas R w = rhs lewat substitusi mundur (Pers. 16)."""
    p = R.shape[0]
    w = np.zeros(p, dtype=float)
    for i in range(p - 1, -1, -1):
        denom = R[i, i]
        if abs(denom) < 1e-14:
            w[i] = 0.0
        else:
            w[i] = (rhs[i] - float(R[i, i + 1 :] @ w[i + 1 :])) / denom
    return w


def fit_ridge_qr(
    X_features: np.ndarray, y: np.ndarray, lam: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standardisasi z-score fitur (kecuali intersep), bentuk matriks augmentasi
    [X ; sqrt(lam) D] w ≈ [y ; 0] (Pers. 18), lalu selesaikan lewat QR (Pers. 15–16).
    """
    n_rows = X_features.shape[0]
    mu = X_features.mean(axis=0)
    sigma = X_features.std(axis=0)
    sigma = np.where(sigma < 1e-12, 1.0, sigma)

    X_std = (X_features - mu) / sigma
    X_design = np.column_stack([np.ones(n_rows, dtype=float), X_std])
    p = X_design.shape[1]

    # D = diag(0, 1, ..., 1) memastikan intersep b_0 tidak dikenai penalti ridge
    sqrt_lam = math.sqrt(max(lam, 0.0))
    D = np.diag([0.0] + [sqrt_lam] * (p - 1))

    A_aug = np.vstack([X_design, D])
    b_aug = np.concatenate([y, np.zeros(p, dtype=float)])

    Q, R = np.linalg.qr(A_aug, mode="reduced")
    rhs = Q.T @ b_aug
    w = back_substitute(R, rhs)
    return w, mu, sigma


def predict_ridge_qr(
    x_raw: np.ndarray, w: np.ndarray, mu: np.ndarray, sigma: np.ndarray
) -> float:
    x_std = (x_raw - mu) / sigma
    x_design = np.concatenate([[1.0], x_std])
    return float(x_design @ w)


def build_design_matrix(
    p_clean: np.ndarray,
    p_actual: np.ndarray,
    S_lat: Optional[np.ndarray],
    q: int,
    h: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Susun baris jangkar ARX untuk direct multi-step forecasting horizon h.
    Indeks 0-based: t_idx berjalan (q - 1) s.d. (T_latih - h - 1),
    sehingga banyak baris tepat T_s = T_latih - q - h + 1 (Subbab III.D).
    """
    T_train = len(p_actual)
    n_rows = T_train - q - h + 1
    if n_rows < 1:
        raise ValueError(f"Data latih terlalu pendek (T={T_train}, q={q}, h={h}).")

    lag_cols = np.column_stack([p_clean[q - 1 - i : T_train - h - i] for i in range(q)])
    if S_lat is not None and S_lat.shape[1] > 0:
        news_cols = S_lat[q - 1 : T_train - h]
        X = np.hstack([lag_cols, news_cols])
    else:
        X = lag_cols

    targets = p_actual[q - 1 + h : T_train].astype(float)
    return X, targets


# ---------------------------------------------------------------------------
# BAGIAN 4: Metrik Evaluasi (Pers. 19–21) & Backtesting Expanding Window
# ---------------------------------------------------------------------------
def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, p_anchor: np.ndarray
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    p_anchor = np.asarray(p_anchor, dtype=float)

    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mape = float(np.mean(np.abs((y_pred - y_true) / y_true)) * 100.0)
    da = float(np.mean(np.sign(y_pred - p_anchor) == np.sign(y_true - p_anchor)) * 100.0)
    return {"rmse": rmse, "mape": mape, "da": da, "n_eval": int(len(y_true))}


def fit_predict_at_cutoff(
    prices_full: np.ndarray,
    docs_full: Sequence[str],
    cutoff_len: int,
    cfg: ModelConfig,
    horizons: Sequence[int],
    include_news: bool = True,
) -> Dict[int, float]:
    """Refit SSA, TF-IDF/LSA, dan ARX-QR hanya dengan data [:cutoff_len]."""
    y_train = prices_full[:cutoff_len]
    p_clean, _, _, _ = ssa_denoise(y_train, L=cfg.L, r_p=cfg.r_p, eta_rp=cfg.eta_rp)

    S_lat: Optional[np.ndarray] = None
    if include_news:
        lsa = SmoothTfidfLSA(k=cfg.k, min_df=cfg.min_df)
        S_lat = lsa.fit_transform(docs_full[:cutoff_len])

    t_last = cutoff_len - 1
    lags_now = p_clean[t_last - np.arange(cfg.q)]
    if include_news and S_lat is not None and S_lat.shape[1] > 0:
        x_now = np.concatenate([lags_now, S_lat[t_last]])
    else:
        x_now = lags_now

    preds: Dict[int, float] = {}
    for h in horizons:
        X_tr, y_tr = build_design_matrix(
            p_clean, y_train, S_lat if include_news else None, cfg.q, h
        )
        w, mu, sigma = fit_ridge_qr(X_tr, y_tr, lam=cfg.lam)
        preds[h] = predict_ridge_qr(x_now, w, mu, sigma)
    return preds


def run_expanding_backtest(
    prices: np.ndarray,
    docs: Sequence[str],
    anchor_indices: Sequence[int],
    max_eval_idx_exclusive: int,
    cfg: ModelConfig,
    horizons: Sequence[int],
    include_news: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding window backtesting dengan target strictly < max_eval_idx_exclusive."""
    detail_rows: List[dict] = []
    for t_idx in anchor_indices:
        valid_h = [h for h in horizons if t_idx + h < max_eval_idx_exclusive]
        if not valid_h:
            continue
        preds = fit_predict_at_cutoff(
            prices, docs, t_idx + 1, cfg, valid_h, include_news=include_news
        )
        for h in valid_h:
            detail_rows.append({
                "t_idx": int(t_idx),
                "h": int(h),
                "p_anchor": float(prices[t_idx]),
                "y_true": float(prices[t_idx + h]),
                "y_pred": float(preds[h]),
            })

    df_detail = pd.DataFrame(detail_rows)
    metric_rows: List[dict] = []
    for h in horizons:
        sub = df_detail[df_detail["h"] == h]
        if sub.empty:
            continue
        m = compute_metrics(sub["y_true"], sub["y_pred"], sub["p_anchor"])
        m["h"] = int(h)
        metric_rows.append(m)
    df_metrics = pd.DataFrame(metric_rows)[["h", "n_eval", "rmse", "mape", "da"]]
    return df_metrics, df_detail


# ---------------------------------------------------------------------------
# BAGIAN 5: Grid Search Validasi 2025 (Cache SSA/LSA -> Cepat & Tanpa Bocor)
# ---------------------------------------------------------------------------
def grid_search_validation(
    prices: np.ndarray,
    docs: Sequence[str],
    val_indices: Sequence[int],
    val_end_exclusive: int,
    L_grid: Sequence[int],
    r_p_val: Optional[int],
    eta_rp: float,
    q_grid: Sequence[int],
    k_grid: Sequence[int],
    lam_grid: Sequence[float],
    horizons: Sequence[int],
    min_df: int = 2,
) -> Tuple[ModelConfig, pd.DataFrame]:
    """Cari kombinasi (L, q, k, lambda) terbaik pada data validasi 2025 (target <= 2025)."""
    ssa_cache: Dict[Tuple[int, int], np.ndarray] = {}
    lsa_cache: Dict[Tuple[int, int], np.ndarray] = {}

    for t_idx in val_indices:
        cutoff_len = t_idx + 1
        for L in L_grid:
            p_clean, _, _, _ = ssa_denoise(
                prices[:cutoff_len], L=L, r_p=r_p_val, eta_rp=eta_rp
            )
            ssa_cache[(t_idx, L)] = p_clean
        for k in k_grid:
            lsa = SmoothTfidfLSA(k=k, min_df=min_df)
            lsa_cache[(t_idx, k)] = lsa.fit_transform(docs[:cutoff_len])

    # Precompute matriks desain terstandardisasi sekali per (L, q, k) agar grid search cepat
    results: List[dict] = []
    total_combos = len(L_grid) * len(q_grid) * len(k_grid) * len(lam_grid)

    for L in L_grid:
        for q in q_grid:
            for k in k_grid:
                # Siapkan cache (X_tr, y_tr, x_now, p_anchor, y_true) per horizon h
                dm_cache: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]] = {}
                for h in horizons:
                    items = []
                    for t_idx in val_indices:
                        if t_idx + h >= val_end_exclusive:
                            continue
                        cutoff_len = t_idx + 1
                        p_clean = ssa_cache[(t_idx, L)]
                        S_lat = lsa_cache[(t_idx, k)]
                        X_tr, y_tr = build_design_matrix(
                            p_clean, prices[:cutoff_len], S_lat, q, h
                        )
                        t_last = cutoff_len - 1
                        lags_now = p_clean[t_last - np.arange(q)]
                        x_now = (
                            np.concatenate([lags_now, S_lat[t_last]])
                            if S_lat.shape[1] > 0
                            else lags_now
                        )
                        items.append((X_tr, y_tr, x_now, float(prices[t_idx]), float(prices[t_idx + h])))
                    if items:
                        dm_cache[h] = items

                for lam in lam_grid:
                    per_h_rmse, per_h_mape, per_h_da = [], [], []
                    for h, items in dm_cache.items():
                        yt, yp, pa = [], [], []
                        for X_tr, y_tr, x_now, p_anc, y_act in items:
                            w, mu, sigma = fit_ridge_qr(X_tr, y_tr, lam=lam)
                            yp.append(predict_ridge_qr(x_now, w, mu, sigma))
                            yt.append(y_act)
                            pa.append(p_anc)
                        m = compute_metrics(np.array(yt), np.array(yp), np.array(pa))
                        per_h_rmse.append(m["rmse"])
                        per_h_mape.append(m["mape"])
                        per_h_da.append(m["da"])

                    results.append({
                        "L": L,
                        "q": q,
                        "k": k,
                        "lam": lam,
                        "val_mean_rmse": round(float(np.mean(per_h_rmse)), 4),
                        "val_mean_mape": round(float(np.mean(per_h_mape)), 4),
                        "val_mean_da": round(float(np.mean(per_h_da)), 2),
                    })

    df_grid = pd.DataFrame(results).sort_values("val_mean_rmse").reset_index(drop=True)
    best = df_grid.iloc[0]
    best_cfg = ModelConfig(
        L=int(best["L"]),
        r_p=r_p_val,
        eta_rp=eta_rp,
        k=int(best["k"]),
        q=int(best["q"]),
        lam=float(best["lam"]),
        min_df=min_df,
    )
    print(f"[Grid] Selesai menguji {total_combos} kombinasi pada validasi 2025.")
    return best_cfg, df_grid


# ---------------------------------------------------------------------------
# BAGIAN 6: Deteksi Titik Penurunan Harga (Subbab III.F)
# ---------------------------------------------------------------------------
def detect_turning_point(
    p_t0: float,
    forecast_curve: Sequence[float],
    c_consec: int = 2,
    eps_drop: float = 0.05,
) -> Dict[str, Optional[float]]:
    """
    Deteksi penurunan dari selisih maju diskrit:
      Delta p_hat_{t0+h} = p_hat_{t0+h} - p_hat_{t0+h-1} < 0
    """
    full = [float(p_t0)] + [float(x) for x in forecast_curve]
    streak = 0
    h_consec: Optional[int] = None
    h_rel: Optional[int] = None

    for h in range(1, len(full)):
        diff = full[h] - full[h - 1]
        streak = streak + 1 if diff < 0 else 0
        if h_consec is None and streak >= c_consec:
            h_consec = h
        if h_rel is None and (full[h] - p_t0) / p_t0 <= -eps_drop:
            h_rel = h

    return {
        "h_consec_drop": h_consec,
        "h_rel_drop": h_rel,
        "min_price_usd": float(np.min(forecast_curve)),
        "h_min_price": int(np.argmin(forecast_curve) + 1),
        "end_pct_chg": float((forecast_curve[-1] - p_t0) / p_t0 * 100.0),
    }


# ---------------------------------------------------------------------------
# BAGIAN 7: Visualisasi Grafik Siap Masuk Bab IV
# ---------------------------------------------------------------------------
def save_charts(
    outdir: Path,
    df_data: pd.DataFrame,
    p_clean_final: np.ndarray,
    ssa_S: np.ndarray,
    ssa_cum: np.ndarray,
    r_p_final: int,
    lsa_S: np.ndarray,
    lsa_cum: np.ndarray,
    k_final: int,
    df_m_arx: pd.DataFrame,
    df_m_ar: pd.DataFrame,
    df_det_arx: pd.DataFrame,
    df_det_ar: pd.DataFrame,
    df_scen: pd.DataFrame,
    df_sens: pd.DataFrame,
    p_t0: float,
    last_date: pd.Timestamp,
) -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 9.5,
    })
    dates = pd.to_datetime(df_data["week_end"])
    prices = df_data["avg_price_usd"].values

    # Fig 1: Dekomposisi SSA & Spektrum Nilai Singular Hankel
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].plot(dates, prices, color="#1f77b4", alpha=0.55, lw=1.2, label="Harga Aktual")
    axes[0].plot(dates, p_clean_final, color="#d62728", lw=2.0, label=f"SSA Bersih (r_p={r_p_final})")
    axes[0].set_title("Deret Harga 32 GB DDR5 & Rekonstruksi SSA")
    axes[0].set_ylabel("Harga Rata-Rata (USD)")
    axes[0].legend()

    idx_s = np.arange(1, len(ssa_S) + 1)
    axes[1].bar(idx_s, ssa_S / ssa_S[0], color="#4c72b0", alpha=0.75, label=r"$\sigma_i / \sigma_1$")
    ax_r = axes[1].twinx()
    ax_r.plot(idx_s, ssa_cum * 100, color="#c44e52", marker="o", ms=4, lw=1.8, label="Energi Kumulatif (%)")
    ax_r.axvline(r_p_final, color="black", ls="--", lw=1.0, label=f"r_p = {r_p_final}")
    axes[1].set_title("Spektrum Nilai Singular Matriks Hankel")
    axes[1].set_xlabel("Indeks Komponen (i)")
    axes[1].set_ylabel("Nilai Singular Ternormalisasi")
    ax_r.set_ylabel("Rasio Energi Kumulatif (%)")
    ax_r.set_ylim(min(90.0, float(ssa_cum[0] * 100) - 2.0), 100.5)
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "fig1_ssa_decomposition.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Energi Kumulatif LSA
    if len(lsa_S) > 0:
        show_n = min(40, len(lsa_S))
        fig, ax1 = plt.subplots(figsize=(7.5, 4.0))
        x = np.arange(1, show_n + 1)
        ax1.bar(x, lsa_S[:show_n], color="#55a868", alpha=0.75, label=r"Nilai Singular $\sigma_i$")
        ax2 = ax1.twinx()
        ax2.plot(x, lsa_cum[:show_n] * 100, color="#dd8452", lw=2.0, label="Energi Kumulatif (%)")
        ax2.axvline(k_final, color="black", ls="--", lw=1.2, label=f"k terpilih = {k_final}")
        ax1.set_title("Spektrum & Rasio Energi Kumulatif LSA (Refit Final)")
        ax1.set_xlabel("Dimensi Subruang Laten (k)")
        ax1.set_ylabel(r"Nilai Singular ($\sigma_i$)")
        ax2.set_ylabel("Rasio Energi Kumulatif (%)")
        ax2.set_ylim(0, 105)
        l1, lb1 = ax1.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / "fig2_lsa_energy.png", bbox_inches="tight")
        plt.close(fig)

    # Fig 3: Perbandingan Metrik Evaluasi Data Uji 2026 per Horizon h
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    for ax, col, title, ylabel in [
        (axes[0], "rmse", "RMSE Uji 2026 (USD)", "RMSE (USD)"),
        (axes[1], "mape", "MAPE Uji 2026 (%)", "MAPE (%)"),
        (axes[2], "da", "Directional Accuracy Uji 2026 (%)", "DA (%)"),
    ]:
        ax.plot(df_m_arx["h"], df_m_arx[col], marker="o", lw=2.0, color="#1f77b4", label="SSA-LSA-ARX")
        ax.plot(df_m_ar["h"], df_m_ar[col], marker="s", lw=2.0, ls="--", color="#ff7f0e", label="SSA-AR (tanpa berita)")
        ax.set_title(title)
        ax.set_xlabel("Horizon h (minggu)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(df_m_arx["h"])
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "fig3_backtest_metrics.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Tracking Aktual vs Prediksi 2026 (h = 1, 4, 8)
    sel_h = [h for h in (1, 4, 8) if h in set(df_det_arx["h"])]
    fig, axes = plt.subplots(len(sel_h), 1, figsize=(9.5, 3.0 * len(sel_h)), sharex=False)
    if len(sel_h) == 1:
        axes = [axes]
    for ax, h in zip(axes, sel_h):
        sub_x = df_det_arx[df_det_arx["h"] == h]
        sub_r = df_det_ar[df_det_ar["h"] == h]
        tgt_dates = dates.iloc[sub_x["t_idx"].values + h].values
        ax.plot(tgt_dates, sub_x["y_true"], color="black", lw=2.0, label="Aktual")
        ax.plot(tgt_dates, sub_x["y_pred"], color="#1f77b4", lw=1.6, label="SSA-LSA-ARX")
        ax.plot(tgt_dates, sub_r["y_pred"], color="#ff7f0e", lw=1.6, ls="--", label="SSA-AR")
        ax.set_title(f"Prediksi Uji 2026 vs Aktual (Horizon h = {h} minggu)")
        ax.set_ylabel("Harga (USD)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "fig4_backtest_tracking.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Proyeksi 12 Minggu & Simulasi Skenario (2027)
    hist_tail = df_data.tail(16)
    hist_dates = pd.to_datetime(hist_tail["week_end"])
    fut_dates = pd.to_datetime(df_scen["forecast_week_end"])
    plot_dates = [last_date] + list(fut_dates)

    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    ax.plot(hist_dates, hist_tail["avg_price_usd"], color="black", lw=2.0, label="Historis Aktual")
    ax.axvline(last_date, color="gray", ls=":", lw=1.3, label=f"Titik Awal t0 ({last_date.date()})")
    for col, lbl, clr, ls in [
        ("pred_baseline", "Baseline (Berita Terkini)", "#1f77b4", "-"),
        ("pred_bearish_append", "Bearish Append (Koreksi AI)", "#d62728", "-"),
        ("pred_bearish_pure", "Bearish Murni (Dok. Sintetis)", "#8c1d18", "--"),
        ("pred_ar_only", "SSA-AR (Tanpa Berita)", "#2ca02c", ":"),
    ]:
        if col in df_scen.columns:
            ax.plot(plot_dates, [p_t0] + list(df_scen[col]), color=clr, ls=ls, marker="o", ms=3.5, lw=1.9, label=lbl)

    ax.set_title("Proyeksi Harga 32 GB DDR5 (12 Minggu ke Depan) & Simulasi Skenario")
    ax.set_ylabel("Harga Rata-Rata (USD)")
    ax.set_xlabel("Akhir Minggu (W-SUN)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(outdir / "fig5_scenario_forecast.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Analisis Sensitivitas Post-Hoc
    if not df_sens.empty:
        params = list(df_sens["varied_param"].unique())
        fig, axes = plt.subplots(1, len(params), figsize=(3.1 * len(params), 3.6))
        if len(params) == 1:
            axes = [axes]
        for ax, p_name in zip(axes, params):
            sub = df_sens[df_sens["varied_param"] == p_name]
            ax.bar(sub["value"].astype(str), sub["test_mean_rmse"], color="#4c72b0", alpha=0.82)
            ax.set_title(f"Sensitivitas {p_name}")
            ax.set_xlabel(p_name)
            ax.set_ylabel("Rata-rata RMSE Uji (USD)")
            ax.tick_params(axis="x", rotation=25)
        fig.suptitle(
            "Analisis Sensitivitas Post-Hoc (Data Uji 2026 — Bukan Pengganti Skor Utama)",
            y=1.03,
            fontsize=10,
        )
        fig.tight_layout()
        fig.savefig(outdir / "fig6_sensitivity.png", bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------
def resolve_data_path(custom: Optional[str]) -> Path:
    if custom:
        p = Path(custom)
        if not p.exists():
            raise FileNotFoundError(f"Dataset tidak ditemukan: {p}")
        return p
    for cand in DEFAULT_DATA_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "File dataset_mingguan.csv tidak ditemukan di data/ maupun folder saat ini. "
        "Gunakan argumen --data <path>."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline SSA + TF-IDF/LSA + ARX-QR untuk Prediksi Harga RAM"
    )
    parser.add_argument("--data", type=str, default=None, help="Path ke dataset_mingguan.csv")
    parser.add_argument("--outdir", type=str, default="outputs", help="Folder penyimpanan hasil & grafik")
    parser.add_argument("--horizon", type=int, default=12, help="Horizon maksimum H (default: 12 minggu)")
    parser.add_argument("--r-p", type=int, default=3, help="Komponen singular SSA tetap (default: 3; abaikan jika --eta-rp dipakai)")
    parser.add_argument("--eta-rp", type=float, default=None, help="Jika diisi (mis. 0.95), pilih r_p otomatis dari ambang energi SSA")
    parser.add_argument("--fast", action="store_true", help="Lewati grid search (pakai default Tabel I)")
    parser.add_argument("--c-consec", type=int, default=2, help="Syarat minggu turun berturut-turut")
    parser.add_argument("--eps-drop", type=float, default=0.05, help="Ambang penurunan relatif (default: 0.05)")
    args = parser.parse_args()

    t_start = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    r_p_setting: Optional[int] = None if args.eta_rp is not None else int(args.r_p)
    eta_rp_setting: float = float(args.eta_rp) if args.eta_rp is not None else 0.95

    data_path = resolve_data_path(args.data)
    df = pd.read_csv(data_path)
    df["week_end_dt"] = pd.to_datetime(df["week_end"])
    df = df.sort_values("week_end_dt").reset_index(drop=True)

    prices = df["avg_price_usd"].astype(float).values
    docs = df["news_text"].fillna("").astype(str).tolist()
    years = df["week_end_dt"].dt.year.values
    N = len(df)
    horizons = list(range(1, args.horizon + 1))

    # Pembagian kronologis sesuai Bab III.E: <=2024 warm-up, 2025 validasi, 2026 uji
    val_indices = [i for i, y in enumerate(years) if y == 2025]
    test_indices = [i for i, y in enumerate(years) if y == 2026]
    if not val_indices or not test_indices:
        raise ValueError("Dataset harus memuat minggu di tahun 2025 (validasi) dan 2026 (uji).")
    val_end_exclusive = test_indices[0]

    print("=" * 74)
    print("PIPELINE SSA + TF-IDF/LSA + ARX-QR (PREDIKSI HARGA 32 GB DDR5)")
    print("=" * 74)
    print(f"Dataset          : {data_path} (N = {N} minggu)")
    print(f"Rentang waktu    : {df['week_start'].iloc[0]} s.d. {df['week_end'].iloc[-1]}")
    print(f"Warm-up (<=2024) : {int((years <= 2024).sum())} minggu")
    print(f"Validasi (2025)  : {len(val_indices)} minggu (indeks {val_indices[0]}..{val_indices[-1]})")
    print(f"Uji (2026)       : {len(test_indices)} minggu (indeks {test_indices[0]}..{test_indices[-1]})")
    print(f"Horizon H        : 1..{args.horizon} minggu")
    print(f"Mode SSA r_p     : {'otomatis eta >= ' + str(eta_rp_setting) if r_p_setting is None else f'tetap r_p = {r_p_setting}'}")

    # 1. Pemilihan Hiperparameter (Hanya pada Validasi 2025)
    if args.fast:
        best_cfg = ModelConfig(
            L=12, r_p=r_p_setting, eta_rp=eta_rp_setting, k=10, q=2, lam=1.0, min_df=2
        )
        print("\n[Mode --fast] Memakai hiperparameter default:", best_cfg)
    else:
        print("\n[1/5] Grid search hiperparameter pada jendela validasi 2025 ...")
        best_cfg, df_grid = grid_search_validation(
            prices=prices,
            docs=docs,
            val_indices=val_indices,
            val_end_exclusive=val_end_exclusive,
            L_grid=[12, 24],
            r_p_val=r_p_setting,
            eta_rp=eta_rp_setting,
            q_grid=[2, 4],
            k_grid=[5, 10, 15],
            lam_grid=[0.01, 0.1, 1.0, 10.0, 100.0],
            horizons=horizons,
            min_df=2,
        )
        df_grid.to_csv(outdir / "grid_search_val_2025.csv", index=False)
        print("  Top 5 kombinasi di validasi 2025:")
        print(df_grid.head(5).to_string(index=False))

    print(
        f"\n  >> Hiperparameter DIKUNCI dari validasi 2025: "
        f"L={best_cfg.L}, r_p={best_cfg.r_p if best_cfg.r_p is not None else f'eta>={best_cfg.eta_rp}'}, "
        f"k={best_cfg.k}, q={best_cfg.q}, lambda={best_cfg.lam}"
    )

    # 2. Evaluasi Uji 2026 (Hiperparameter Dikunci, Parameter Internal Refit tiap t_j)
    print("\n[2/5] Menjalankan backtesting expanding window pada data uji 2026 ...")
    df_m_arx, df_det_arx = run_expanding_backtest(
        prices, docs, test_indices, N, best_cfg, horizons, include_news=True
    )
    df_m_ar, df_det_ar = run_expanding_backtest(
        prices, docs, test_indices, N, best_cfg, horizons, include_news=False
    )

    # Pembanding Naive (Persistence): p_hat_{t_j + h} = p_{t_j}
    naive_rows = []
    for h in horizons:
        sub = df_det_arx[df_det_arx["h"] == h]
        m = compute_metrics(sub["y_true"], sub["p_anchor"], sub["p_anchor"])
        m["h"] = int(h)
        naive_rows.append(m)
    df_m_naive = pd.DataFrame(naive_rows)[["h", "n_eval", "rmse", "mape", "da"]]

    df_metrics = (
        df_m_arx.rename(columns={"rmse": "rmse_arx", "mape": "mape_arx", "da": "da_arx"})
        .merge(
            df_m_ar[["h", "rmse", "mape", "da"]].rename(
                columns={"rmse": "rmse_ar", "mape": "mape_ar", "da": "da_ar"}
            ),
            on="h",
        )
        .merge(
            df_m_naive[["h", "rmse", "mape"]].rename(
                columns={"rmse": "rmse_naive", "mape": "mape_naive"}
            ),
            on="h",
        )
    )
    df_metrics["rmse_diff_arx_minus_ar"] = (
        df_metrics["rmse_arx"] - df_metrics["rmse_ar"]
    ).round(2)
    df_metrics.to_csv(outdir / "metrics_test_2026.csv", index=False)

    df_det_out = df_det_arx.rename(columns={"y_pred": "pred_arx"}).merge(
        df_det_ar[["t_idx", "h", "y_pred"]].rename(columns={"y_pred": "pred_ar"}),
        on=["t_idx", "h"],
    )
    df_det_out.insert(1, "anchor_week_end", df["week_end"].iloc[df_det_out["t_idx"].values].values)
    df_det_out.insert(
        3, "target_week_end", df["week_end"].iloc[df_det_out["t_idx"].values + df_det_out["h"].values].values
    )
    df_det_out.to_csv(outdir / "predictions_test_2026.csv", index=False)

    print("\n  HASIL UJI 2026 (Hiperparameter Fix):")
    print(df_metrics.round(2).to_string(index=False))
    print(
        f"\n  Rata-rata lintas h=1..{args.horizon} | "
        f"SSA-LSA-ARX: RMSE=${df_m_arx['rmse'].mean():.2f}, MAPE={df_m_arx['mape'].mean():.2f}%, DA={df_m_arx['da'].mean():.1f}% | "
        f"SSA-AR: RMSE=${df_m_ar['rmse'].mean():.2f}, MAPE={df_m_ar['mape'].mean():.2f}%, DA={df_m_ar['da'].mean():.1f}% | "
        f"Naive: RMSE=${df_m_naive['rmse'].mean():.2f}, MAPE={df_m_naive['mape'].mean():.2f}%"
    )

    # 3. Analisis Sensitivitas Post-Hoc (Terpisah dari Skor Utama)
    print("\n[3/5] Menjalankan analisis sensitivitas post-hoc (L, r_p, k, q, lambda) ...")
    sens_specs = [
        ("L", [8, 12, 16, 24]),
        ("r_p", [1, 2, 3, 4]),
        ("k", [3, 5, 10, 15, 20]),
        ("q", [1, 2, 4, 6]),
        ("lambda", [0.01, 0.1, 1.0, 10.0, 100.0]),
    ]
    sens_rows = []
    for p_name, vals in sens_specs:
        for v in vals:
            kw = dict(
                L=best_cfg.L,
                r_p=best_cfg.r_p,
                eta_rp=best_cfg.eta_rp,
                k=best_cfg.k,
                q=best_cfg.q,
                lam=best_cfg.lam,
                min_df=best_cfg.min_df,
            )
            if p_name == "lambda":
                kw["lam"] = float(v)
            else:
                kw[p_name] = int(v)
            cfg_s = ModelConfig(**kw)
            df_ms, _ = run_expanding_backtest(
                prices, docs, test_indices, N, cfg_s, horizons, include_news=True
            )
            sens_rows.append({
                "varied_param": p_name,
                "value": v,
                "test_mean_rmse": round(float(df_ms["rmse"].mean()), 2),
                "test_mean_mape": round(float(df_ms["mape"].mean()), 2),
                "test_mean_da": round(float(df_ms["da"].mean()), 2),
            })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(outdir / "sensitivity_test_2026.csv", index=False)

    # 4. Refit Final pada 100% Data (T_latih = N) -> Proyeksi 2027 & Skenario
    print("\n[4/5] Refit final pada seluruh data (T_latih = N) & simulasi skenario ...")
    p_clean_final, ssa_S, ssa_cum, r_p_final = ssa_denoise(
        prices, L=best_cfg.L, r_p=best_cfg.r_p, eta_rp=best_cfg.eta_rp
    )
    lsa_final = SmoothTfidfLSA(k=best_cfg.k, min_df=best_cfg.min_df)
    S_lat_final = lsa_final.fit_transform(docs)
    df_lsa_terms = lsa_final.top_terms_table(top_n=8)
    df_lsa_terms.to_csv(outdir / "lsa_top_terms.csv", index=False)

    t_last = N - 1
    p_t0 = float(prices[t_last])
    last_date = df["week_end_dt"].iloc[t_last]
    lags_t0 = p_clean_final[t_last - np.arange(best_cfg.q)]

    doc_latest = docs[t_last]
    s_base = lsa_final.transform_single(doc_latest)
    s_bear_append = lsa_final.transform_single(f"{doc_latest} {BEARISH_SCENARIO_DOC}".strip())
    s_bear_pure = lsa_final.transform_single(BEARISH_SCENARIO_DOC)
    s_bull_pure = lsa_final.transform_single(BULLISH_SCENARIO_DOC)

    scen_rows = []
    for h in horizons:
        X_arx, y_arx = build_design_matrix(p_clean_final, prices, S_lat_final, best_cfg.q, h)
        w_arx, mu_arx, sig_arx = fit_ridge_qr(X_arx, y_arx, lam=best_cfg.lam)

        X_ar, y_ar = build_design_matrix(p_clean_final, prices, None, best_cfg.q, h)
        w_ar, mu_ar, sig_ar = fit_ridge_qr(X_ar, y_ar, lam=best_cfg.lam)

        fut_dt = (last_date + pd.Timedelta(weeks=h)).strftime("%Y-%m-%d")
        row = {
            "h": h,
            "forecast_week_end": fut_dt,
            "pred_baseline": round(predict_ridge_qr(np.concatenate([lags_t0, s_base]), w_arx, mu_arx, sig_arx), 2),
            "pred_bearish_append": round(predict_ridge_qr(np.concatenate([lags_t0, s_bear_append]), w_arx, mu_arx, sig_arx), 2),
            "pred_bearish_pure": round(predict_ridge_qr(np.concatenate([lags_t0, s_bear_pure]), w_arx, mu_arx, sig_arx), 2),
            "pred_bullish_pure": round(predict_ridge_qr(np.concatenate([lags_t0, s_bull_pure]), w_arx, mu_arx, sig_arx), 2),
            "pred_ar_only": round(predict_ridge_qr(lags_t0, w_ar, mu_ar, sig_ar), 2),
        }
        row["diff_bear_minus_base"] = round(row["pred_bearish_append"] - row["pred_baseline"], 2)
        scen_rows.append(row)

    df_scen = pd.DataFrame(scen_rows)
    df_scen.to_csv(outdir / "scenario_forecast_2027.csv", index=False)

    print(
        f"  SSA Final: L={best_cfg.L}, r_p={r_p_final} "
        f"(energi kumulatif = {ssa_cum[r_p_final - 1] * 100:.4f}%)"
    )
    if lsa_final.k_eff_ > 0:
        print(
            f"  LSA Final: kosakata={len(lsa_final.vocab_)} kata, k={lsa_final.k_eff_} "
            f"(energi kumulatif = {lsa_final.energy_ratios_[lsa_final.k_eff_ - 1] * 100:.2f}%)"
        )
    print(f"\n  Titik Awal t0 ({last_date.date()}): Harga Aktual = ${p_t0:.2f}")
    print(df_scen.to_string(index=False))

    print(f"\n  Deteksi Titik Balik Penurunan (c={args.c_consec} minggu, eps={args.eps_drop*100:.0f}%):")
    for col, label in [
        ("pred_baseline", "Baseline"),
        ("pred_bearish_append", "Bearish Append"),
        ("pred_bearish_pure", "Bearish Murni"),
        ("pred_ar_only", "SSA-AR"),
    ]:
        tp = detect_turning_point(p_t0, df_scen[col].values, args.c_consec, args.eps_drop)
        print(
            f"    - {label:<16}: turun >= {args.c_consec} mgg di h={tp['h_consec_drop']} | "
            f"turun >= {args.eps_drop*100:.0f}% di h={tp['h_rel_drop']} | "
            f"titik terendah=${tp['min_price_usd']:.2f} (h={tp['h_min_price']}) | "
            f"akhir h={args.horizon}: {tp['end_pct_chg']:+.1f}%"
        )

    # 5. Simpan Grafik Bab IV
    print("\n[5/5] Membuat grafik PNG di folder outputs/ ...")
    save_charts(
        outdir=outdir,
        df_data=df,
        p_clean_final=p_clean_final,
        ssa_S=ssa_S,
        ssa_cum=ssa_cum,
        r_p_final=r_p_final,
        lsa_S=lsa_final.singular_values_,
        lsa_cum=lsa_final.energy_ratios_,
        k_final=lsa_final.k_eff_,
        df_m_arx=df_m_arx,
        df_m_ar=df_m_ar,
        df_det_arx=df_det_arx,
        df_det_ar=df_det_ar,
        df_scen=df_scen,
        df_sens=df_sens,
        p_t0=p_t0,
        last_date=last_date,
    )

    elapsed = time.time() - t_start
    print(f"\nSELESAI dalam {elapsed:.1f} detik! Semua tabel & grafik tersimpan di: {outdir.resolve()}")


if __name__ == "__main__":
    main()
