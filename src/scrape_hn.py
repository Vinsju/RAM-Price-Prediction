#!/usr/bin/env python3
"""
Pengambil Data Berita Industri (Algolia Hacker News Search API)
& Penyelaras Mingguan dengan Harga RAM 32GB DDR5 Pangoly (Mei 2022 - Des 2026)

Keunggulan:
  - Gratis, publik, tanpa API key, tanpa proteksi anti-bot (JSON bersih).
  - Otomatis memecah rentang waktu secara rekursif jika hasil > 950 hit
    (mengatasi batas 1.000 hasil per kueri milik Algolia HN).
  - Menyimpan cache hasil mentah ke data/hn_stories_all.csv sehingga filter
    kata kunci / min-points bisa diubah tanpa mengunduh ulang.

Instalasi dependensi:
  pip install requests pandas

Contoh pemakaian:
  python scrape_hn.py
  python scrape_hn.py --align-only --min-points 5
  python scrape_hn.py --include-partial-weeks
  python scrape_hn.py --titles-only
"""

from __future__ import annotations

import argparse
import html
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Konfigurasi Umum
# ---------------------------------------------------------------------------
HN_API_URL = "https://hn.algolia.com/api/v1/search_by_date"

DATA_DIR = Path("data")
PANGOLY_CANDIDATES = [
    DATA_DIR / "pangoly_32gb_ddr5_daily.csv",
    Path("pangoly_32gb_ddr5_daily.csv"),
]
HN_ALL_CSV = DATA_DIR / "hn_stories_all.csv"
HN_FILTERED_CSV = DATA_DIR / "hn_stories_filtered.csv"
WEEKLY_CSV = DATA_DIR / "dataset_mingguan.csv"

# Kueri pencarian ke Algolia HN (berfokus pada memori/DRAM/DDR5/HBM & siklus AI)
SEARCH_QUERIES: List[str] = [
    # Inti hardware & produsen memori
    "DRAM",
    "DDR5",
    "DDR4",
    "HBM",
    "LPDDR5",
    "SDRAM",
    "Micron",
    '"SK Hynix"',
    "TrendForce",
    # Harga, kelangkaan, dan pasokan RAM/memori
    '"RAM price"',
    '"RAM prices"',
    '"RAM shortage"',
    '"RAM crisis"',
    '"memory price"',
    '"memory prices"',
    '"memory shortage"',
    '"memory oversupply"',
    '"memory glut"',
    '"memory chip"',
    '"memory chips"',
    '"memory market"',
    '"memory demand"',
    '"Samsung memory"',
    '"Samsung DRAM"',
    '"Samsung HBM"',
    # Narasi makro belanja & koreksi AI / siklus semikonduktor
    '"AI capex"',
    '"AI bubble"',
    '"data center capex"',
    '"data center spending"',
    '"chip oversupply"',
    '"semiconductor oversupply"',
    '"DRAM oversupply"',
    '"inventory correction"',
]


# Filter Relevansi Pasca-Unduh (Mengurangi Noise Pemrograman/Game di HN)

# Pola kuat: langsung lolos tanpa syarat tambahan
STRONG_KEEP_RE = re.compile(
    r"\b("
    r"ddr[45]|lpddr\d*|hbm\d*e?|sdram|u?dimm|so-?dimm|gddr\d*|"
    r"sk\s+hynix|micron|trendforce|"
    r"ram\s+(?:price|prices|pricing|shortage|oversupply|supply|market|"
    r"kit|kits|cost|costs|crisis|hike|surge|drop|glut|inventory|expensive|cheap)|"
    r"memory\s+(?:price|prices|pricing|shortage|oversupply|supply|market|"
    r"chip|chips|module|modules|kit|kits|contract|spot|maker|makers|"
    r"demand|cost|costs|glut|inventory|crisis|surge|hike|drop|wafer|fab|allocation)|"
    r"ai\s+(?:capex|bubble|spending|spend|infrastructure|slowdown|correction|overbuild|glut|bust|selloff)|"
    r"data\s*center\s+(?:capex|spending|spend|buildout|overbuild|slowdown|memory|dram|demand)|"
    r"hyperscaler(?:s)?\b.*\b(?:capex|spend|spending|slowdown|cut|cuts|memory|dram|ai)|"
    r"(?:chip|semiconductor|dram|memory|nand)\s+(?:oversupply|glut|shortage|inventory\s+correction|price|prices|pricing)|"
    r"inventory\s+correction|"
    r"dram\s+(?:price|prices|pricing|shortage|oversupply|supply|market|maker|makers|contract|spot|demand|cost|costs|cycle|fab|wafer|chip|chips|memory)"
    r")\b",
    re.IGNORECASE,
)

# Pola kontekstual: Samsung/DRAM umum lolos bila ada kata kunci memori/pasar
SAMSUNG_CTX_RE = re.compile(r"\bsamsung\b", re.IGNORECASE)
MARKET_MEM_CTX_RE = re.compile(
    r"\b(memory|ram|dram|ddr[45]|hbm\d*e?|nand|wafer|fab|chip|chips|"
    r"capex|oversupply|shortage|price|prices|pricing|inventory|profit|earnings|semiconductor)\b",
    re.IGNORECASE,
)

# Pola pemrograman/non-pasar yang dihindari bila tidak ada pola kuat
SW_NOISE_RE = re.compile(
    r"\b("
    r"ram\s*disk|ramdisk|memory\s+(?:safety|leak|leaks|allocator|management|"
    r"pool|corruption|profiling|ordering|barrier|model|mapped|map)|"
    r"garbage\s+collect\w*|borrow\s+checker|rust\s+memory|"
    r"agent\s+memory|llm\s+memory|long[- ]term\s+memory|working\s+memory|"
    r"flash\s+memory\s+card|sd\s+card|dram\s+refresh|rowhammer|"
    r"dram\s+controller|verilog|fpga|benchmark\w*\s+ddr"
    r")\b",
    re.IGNORECASE,
)

# Khusus untuk kata "DRAM" polos: lolos bila tidak termasuk noise teknis murni
DRAM_TERM_RE = re.compile(r"\bdram\b", re.IGNORECASE)

TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+")


def clean_html_text(raw: Optional[str], max_chars: int = 350) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    txt = html.unescape(raw)
    txt = TAG_RE.sub(" ", txt)
    txt = URL_RE.sub(" ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if len(txt) > max_chars:
        txt = txt[:max_chars].rsplit(" ", 1)[0]
    return txt

HARD_NOISE_RE = re.compile(
    r"("
    r"sub[- ]?micron|"
    r"\b\d+(?:\.\d+)?-(?:µ|u)?microns?\b|"
    r"\bmicrons?\s+(?:resolution|accuracy|precision|scale|thickness|diameter|pitch|filter|laser|lens|pixel|beam|node|process|particle)\b|"
    r"\b(?:uart|jtag|microsd|wifi\s+secrets)\b|"
    r"\bmicron\s+computers\b"
    r")",
    re.IGNORECASE,
)

CORE_RAM_MARKET_RE = re.compile(
    r"\b(ddr[45]|lpddr\d*|hbm\d*e?|dram|sdram|sk\s+hynix|trendforce|"
    r"ram\s+(?:price|prices|shortage|crisis|market)|"
    r"memory\s+(?:price|prices|shortage|crisis|oversupply|market)|"
    r"ai\s+(?:bubble|capex))\b",
    re.IGNORECASE,
)

def is_relevant_hn_story(title: str, story_text: str = "") -> bool:
    t = title or ""
    if not t.strip():
        return False

    if HARD_NOISE_RE.search(t) and not CORE_RAM_MARKET_RE.search(t):
        return False
    
    # 1. Jika murni artikel teknis/pemrograman memori dan tidak memuat frasa pasar kuat
    if SW_NOISE_RE.search(t) and not re.search(
        r"\b(price|prices|pricing|shortage|oversupply|supply|market|cost|costs|"
        r"crisis|hike|surge|drop|glut|inventory|capex|bubble|spending|micron|"
        r"sk\s+hynix|trendforce|contract|spot|demand|fab|wafer)\b",
        t,
        re.IGNORECASE,
    ):
        return False

    # 2. Pola pasar/harga/memori kuat
    if STRONG_KEEP_RE.search(t):
        return True

    # 3. Konteks Samsung + memori/pasar
    if SAMSUNG_CTX_RE.search(t) and MARKET_MEM_CTX_RE.search(t):
        return True

    # 4. Berita bertopik "DRAM" polos (selama bukan noise teknis di langkah 1)
    if DRAM_TERM_RE.search(t):
        return True

    # 5. Cek singkat di story_text bila judul agak umum (hanya untuk frasa kuat)
    if story_text and STRONG_KEEP_RE.search(story_text) and not SW_NOISE_RE.search(t):
        return True

    return False


def to_unix_utc(date_str: str, end_of_day: bool = False) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    if end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59)
    return int(dt.replace(tzinfo=timezone.utc).timestamp())


def request_json(
    session: requests.Session, params: dict, max_retries: int = 4, timeout: int = 25
) -> dict:
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(HN_API_URL, params=params, timeout=timeout)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                wait = 2.0 * attempt
                print(f"    [HTTP {resp.status_code}] retry {attempt}/{max_retries} dalam {wait:.1f}s")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            wait = 1.5 * attempt
            print(f"    [ERR] {exc} (retry {attempt}/{max_retries} dalam {wait:.1f}s)")
            time.sleep(wait)
    raise RuntimeError(f"Gagal memanggil Algolia HN API ({params}): {last_err}")


def fetch_query_range(
    session: requests.Session,
    query: str,
    start_ts: int,
    end_ts: int,
    delay: float = 0.25,
    hits_per_page: int = 100,
    max_hits_threshold: int = 950,
    depth: int = 0,
) -> List[dict]:
    """Ambil semua story untuk 1 kueri di [start_ts, end_ts]; pecah rentang jika > 950 hit."""
    base_params = {
        "query": query,
        "tags": "story",
        "restrictSearchableAttributes": "title",
        "numericFilters": f"created_at_i>={start_ts},created_at_i<={end_ts}",
        "hitsPerPage": hits_per_page,
        "page": 0,
    }
    first = request_json(session, base_params)
    nb_hits = int(first.get("nbHits", 0))
    nb_pages = int(first.get("nbPages", 0))

    # Jika mendekati batas 1.000 hasil Algolia dan rentang masih > 1 hari, pecah dua
    if nb_hits >= max_hits_threshold and (end_ts - start_ts) > 86400 and depth < 12:
        mid = (start_ts + end_ts) // 2
        if delay > 0:
            time.sleep(delay)
        left = fetch_query_range(
            session, query, start_ts, mid, delay, hits_per_page, max_hits_threshold, depth + 1
        )
        right = fetch_query_range(
            session, query, mid + 1, end_ts, delay, hits_per_page, max_hits_threshold, depth + 1
        )
        return left + right

    hits: List[dict] = list(first.get("hits", []))
    for page in range(1, nb_pages):
        if delay > 0:
            time.sleep(delay)
        params = dict(base_params, page=page)
        data = request_json(session, params)
        page_hits = data.get("hits", [])
        if not page_hits:
            break
        hits.extend(page_hits)

    if delay > 0:
        time.sleep(delay)
    return hits


def run_fetch_hn(
    start_date: str = "2022-05-01",
    end_date: str = "2026-12-22",
    delay: float = 0.25,
) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    start_ts = to_unix_utc(start_date, end_of_day=False)
    end_ts = to_unix_utc(end_date, end_of_day=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "AcademicResearch-RAMPricePaper/1.0"})

    # Simpan unik berdasarkan objectID, gabungkan kueri yang cocok
    store: Dict[str, dict] = {}
    print(f"[HN] Mengambil {len(SEARCH_QUERIES)} kueri ({start_date} s.d. {end_date} UTC) ...")

    for idx, q in enumerate(SEARCH_QUERIES, start=1):
        hits = fetch_query_range(session, q, start_ts, end_ts, delay=delay)
        added = 0
        for h in hits:
            oid = str(h.get("objectID", "")).strip()
            title = (h.get("title") or "").strip()
            if not oid or not title:
                continue
            if oid not in store:
                created_at = h.get("created_at") or ""
                dt_str = created_at[:10] if len(created_at) >= 10 else ""
                store[oid] = {
                    "object_id": oid,
                    "date": dt_str,
                    "created_at": created_at,
                    "title": re.sub(r"\s+", " ", title).strip(),
                    "story_text": clean_html_text(h.get("story_text")),
                    "url": h.get("url") or f"https://news.ycombinator.com/item?id={oid}",
                    "hn_url": f"https://news.ycombinator.com/item?id={oid}",
                    "author": h.get("author") or "",
                    "points": int(h.get("points") or 0),
                    "num_comments": int(h.get("num_comments") or 0),
                    "matched_queries": {q},
                }
                added += 1
            else:
                store[oid]["matched_queries"].add(q)
        print(f"  [{idx:02d}/{len(SEARCH_QUERIES)}] {q:<26} -> {len(hits):4d} hit, +{added:3d} baru")

    rows = []
    for item in store.values():
        row = dict(item)
        row["matched_queries"] = " | ".join(sorted(item["matched_queries"]))
        rows.append(row)

    df_all = pd.DataFrame(rows)
    if df_all.empty:
        print("[HN] Tidak ada artikel yang kembali dari API.")
        return df_all

    df_all = df_all.sort_values(["date", "object_id"]).reset_index(drop=True)
    df_all.to_csv(HN_ALL_CSV, index=False)
    print(f"[HN] Total unik sebelum filter -> {len(df_all)} story ({HN_ALL_CSV})")
    return df_all


def filter_hn_stories(
    df_all: pd.DataFrame, min_points: int = 0
) -> pd.DataFrame:
    if df_all.empty:
        return df_all.copy()

    df = df_all.copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["story_text"] = df["story_text"].fillna("").astype(str)
    df["points"] = pd.to_numeric(df["points"], errors="coerce").fillna(0).astype(int)
    df["num_comments"] = pd.to_numeric(df["num_comments"], errors="coerce").fillna(0).astype(int)

    mask_rel = [
        is_relevant_hn_story(t, st)
        for t, st in zip(df["title"], df["story_text"])
    ]
    mask_pts = df["points"] >= min_points
    df_filt = df[pd.Series(mask_rel, index=df.index) & mask_pts].copy()
    df_filt = df_filt.sort_values(["date", "object_id"]).reset_index(drop=True)
    df_filt.to_csv(HN_FILTERED_CSV, index=False)
    print(
        f"[Filter] Lolos relevansi (min_points={min_points}) -> "
        f"{len(df_filt)} / {len(df)} story ({HN_FILTERED_CSV})"
    )
    return df_filt


def find_pangoly_csv(custom_path: Optional[str] = None) -> Path:
    if custom_path:
        p = Path(custom_path)
        if not p.exists():
            raise FileNotFoundError(f"File harga tidak ditemukan: {p}")
        return p
    for cand in PANGOLY_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "File pangoly_32gb_ddr5_daily.csv tidak ditemukan di data/ maupun folder saat ini. "
        "Gunakan --pangoly-csv <path>."
    )


def align_with_pangoly(
    df_news: pd.DataFrame,
    pangoly_csv_path: Path,
    full_weeks_only: bool = True,
    titles_only: bool = False,
) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    prices = pd.read_csv(pangoly_csv_path)
    prices["date"] = pd.to_datetime(prices["date"])
    prices["avg_price_usd"] = pd.to_numeric(prices["avg_price_usd"], errors="coerce")
    prices = prices.dropna(subset=["date", "avg_price_usd"]).sort_values("date")
    prices["week_end"] = prices["date"].dt.to_period("W-SUN").dt.end_time.dt.normalize()

    week_counts = prices.groupby("week_end")["date"].nunique()
    if full_weeks_only:
        valid_weeks = week_counts[week_counts == 7].index
        full_weeks = pd.date_range(valid_weeks.min(), valid_weeks.max(), freq="W-SUN")
    else:
        full_weeks = pd.date_range(prices["week_end"].min(), prices["week_end"].max(), freq="W-SUN")

    weekly_price = (
        prices.groupby("week_end")["avg_price_usd"]
        .mean()
        .reindex(full_weeks)
    )
    price_interpolated = weekly_price.isna()
    weekly_price = weekly_price.interpolate(method="linear").bfill().ffill()

    news = df_news.copy()
    if not news.empty:
        news["date"] = pd.to_datetime(news["date"])
        news["title"] = news["title"].fillna("").astype(str).str.strip()
        news["story_text"] = news["story_text"].fillna("").astype(str).str.strip()
        news["points"] = pd.to_numeric(news["points"], errors="coerce").fillna(0).astype(int)
        news["num_comments"] = pd.to_numeric(news["num_comments"], errors="coerce").fillna(0).astype(int)
        news["week_end"] = news["date"].dt.to_period("W-SUN").dt.end_time.dt.normalize()

        if titles_only:
            news["doc_piece"] = news["title"]
        else:
            news["doc_piece"] = [
                f"{t}. {st}" if st else t
                for t, st in zip(news["title"], news["story_text"])
            ]

        weekly_news = (
            news.groupby("week_end")
            .agg(
                news_count=("title", "count"),
                total_points=("points", "sum"),
                total_comments=("num_comments", "sum"),
                titles=("title", lambda s: " | ".join(s)),
                news_text=("doc_piece", lambda s: " ".join(s)),
            )
            .reindex(full_weeks)
        )
    else:
        weekly_news = pd.DataFrame(
            index=full_weeks,
            data={
                "news_count": 0,
                "total_points": 0,
                "total_comments": 0,
                "titles": "",
                "news_text": "",
            },
        )

    weekly_news["news_count"] = weekly_news["news_count"].fillna(0).astype(int)
    weekly_news["total_points"] = weekly_news["total_points"].fillna(0).astype(int)
    weekly_news["total_comments"] = weekly_news["total_comments"].fillna(0).astype(int)
    weekly_news["titles"] = weekly_news["titles"].fillna("")
    weekly_news["news_text"] = weekly_news["news_text"].fillna("")

    aligned = pd.DataFrame({
        "t": range(1, len(full_weeks) + 1),
        "week_start": (full_weeks - pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
        "week_end": full_weeks.strftime("%Y-%m-%d"),
        "avg_price_usd": weekly_price.values.round(2),
        "price_interpolated": price_interpolated.values,
        "news_count": weekly_news["news_count"].values,
        "total_points": weekly_news["total_points"].values,
        "total_comments": weekly_news["total_comments"].values,
        "titles": weekly_news["titles"].values,
        "news_text": weekly_news["news_text"].values,
    })
    aligned.to_csv(WEEKLY_CSV, index=False)

    w_years = pd.to_datetime(aligned["week_end"]).dt.year
    empty_weeks = int((aligned["news_count"] == 0).sum())
    interp_weeks = int(aligned["price_interpolated"].sum())
    print(
        f"\n[Align] Selesai -> {WEEKLY_CSV}\n"
        f"  Sumber harga       : {pangoly_csv_path}\n"
        f"  Total periode N    : {len(aligned)} minggu "
        f"({aligned['week_start'].iloc[0]} s.d. {aligned['week_end'].iloc[-1]})\n"
        f"  Komposisi tahun    : <=2024={int((w_years <= 2024).sum())} | "
        f"2025={int((w_years == 2025).sum())} | 2026={int((w_years == 2026).sum())}\n"
        f"  Harga interpolasi  : {interp_weeks} minggu\n"
        f"  Minggu tanpa berita: {empty_weeks} minggu ({empty_weeks / len(aligned) * 100:.1f}%)\n"
        f"  Total berita masuk : {int(aligned['news_count'].sum())} story"
    )
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ambil berita Algolia Hacker News & selaraskan dengan harga RAM Pangoly"
    )
    parser.add_argument("--start", type=str, default="2022-05-01", help="Tanggal awal UTC (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2026-12-22", help="Tanggal akhir UTC (YYYY-MM-DD)")
    parser.add_argument("--delay", type=float, default=0.25, help="Jeda antar request (detik)")
    parser.add_argument("--min-points", type=int, default=0, help="Filter minimum poin HN (default: 0)")
    parser.add_argument("--align-only", action="store_true", help="Pakai data/hn_stories_all.csv tanpa unduh ulang")
    parser.add_argument("--pangoly-csv", type=str, default=None, help="Path custom ke pangoly_32gb_ddr5_daily.csv")
    parser.add_argument(
        "--include-partial-weeks",
        action="store_true",
        help="Sertakan minggu ujung yang kurang dari 7 hari (241 minggu)",
    )
    parser.add_argument(
        "--titles-only",
        action="store_true",
        help="Gunakan judul saja di kolom news_text (tanpa story_text)",
    )
    args = parser.parse_args()

    if args.align_only:
        if not HN_ALL_CSV.exists():
            raise FileNotFoundError(f"Belum ada {HN_ALL_CSV}. Jalankan tanpa --align-only terlebih dahulu.")
        df_all = pd.read_csv(HN_ALL_CSV)
        print(f"[HN] Memuat cache lokal: {len(df_all)} story dari {HN_ALL_CSV}")
    else:
        df_all = run_fetch_hn(args.start, args.end, args.delay)

    df_filt = filter_hn_stories(df_all, min_points=args.min_points)
    pangoly_path = find_pangoly_csv(args.pangoly_csv)
    align_with_pangoly(
        df_filt,
        pangoly_path,
        full_weeks_only=not args.include_partial_weeks,
        titles_only=args.titles_only,
    )


if __name__ == "__main__":
    main()
