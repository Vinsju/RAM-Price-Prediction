#!/usr/bin/env python3
"""
Scraper & Penyelaras Data Mingguan (Mei 2022 - Desember 2026)
Sumber:
  1) Pangoly 32GB DDR5 Price Trends (region US, USD)
  2) TechPowerUp News Archive (?month=MMYY)

Contoh pemakaian:
  python scrape_data.py all
  python scrape_data.py pangoly
  python scrape_data.py pangoly --pangoly-file data/pangoly_raw.json
  python scrape_data.py tpu --start 2022-05 --end 2026-12 --delay 2.0
  python scrape_data.py align
"""

from __future__ import annotations

import argparse
import calendar
import json
import random
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Konfigurasi Umum
# ---------------------------------------------------------------------------
PANGOLY_URL = "https://pangoly.com/en/price-trends/ram/32gb-ddr5?r=US"
TPU_ARCHIVE_URL = "https://www.techpowerup.com/news-archive?month={mmyy}"

DATA_DIR = Path("data")
TPU_CACHE_DIR = DATA_DIR / "cache_tpu"
PANGOLY_CSV = DATA_DIR / "pangoly_32gb_ddr5_daily.csv"
PANGOLY_DEBUG_HTML = DATA_DIR / "debug_pangoly.html"
TPU_ALL_CSV = DATA_DIR / "tpu_news_all.csv"
TPU_FILTERED_CSV = DATA_DIR / "tpu_news_filtered.csv"
WEEKLY_CSV = DATA_DIR / "dataset_mingguan.csv"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Rentang timestamp valid (2021-01-01 s.d. 2028-01-01 UTC)
MIN_TS_SEC = 1_609_459_200
MAX_TS_SEC = 1_830_297_600

# ---------------------------------------------------------------------------
# Filter Kata Kunci Berita (Dua Tingkat agar Noise Game/HP Berkurang)
# ---------------------------------------------------------------------------
PRIMARY_KW = re.compile(
    r"\b("
    r"dram|ddr5|ddr4|hbm\d*e?|lpddr\d*|sdram|udimm|so-?dimm|dimm|"
    r"memory\s+(?:price|prices|pricing|shortage|oversupply|supply|market|"
    r"chip|chips|module|modules|kit|kits|contract|spot|maker|makers|"
    r"demand|cost|costs|glut|inventory)|"
    r"ram\s+(?:price|prices|pricing|shortage|oversupply|supply|market|"
    r"kit|kits|demand|cost|costs)|"
    r"ai\s+(?:capex|bubble|memory|boom|spending|infrastructure|slowdown|correction)|"
    r"oversupply|inventory\s+correction|"
    r"sk\s+hynix|micron"
    r")\b",
    re.IGNORECASE,
)

# Kata umum seperti Samsung/data center/TrendForce hanya lolos jika didampingi konteks memori/AI
CONTEXT_ENTITY_KW = re.compile(
    r"\b(samsung|trendforce|data\s*center|hyperscaler|nand|semiconductor)\b",
    re.IGNORECASE,
)
CONTEXT_TOPIC_KW = re.compile(
    r"\b(memory|ram|dram|ddr5|ddr4|hbm|capex|oversupply|wafer|"
    r"inventory|supply|shortage|price|prices|pricing)\b",
    re.IGNORECASE,
)

# Regex parsing TechPowerUp
TPU_NEWS_HREF_RE = re.compile(r"^/\d{5,}/[a-z0-9][a-z0-9\-_]*$", re.IGNORECASE)
TPU_DATE_RE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+"
    r"(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})\b",
    re.IGNORECASE,
)

# Regex multi-pola ekstraksi grafik harga Pangoly
JS_TS_ARRAY_RE = re.compile(
    r"\[\s*(?:\[\s*\d{10,13}\s*,\s*\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)*\s*\]\s*,?\s*){10,}\]"
)
GCHART_DATE_RE = re.compile(
    r"Date\(\s*(20\d{2})\s*,\s*(\d{1,2})\s*,\s*(\d{1,2})\s*\)[^0-9]{1,30}(\d{2,4}(?:\.\d+)?)"
)
ISO_DICT_RE = re.compile(
    r'\{[^{}]*["\'](?:date|x|label|t)["\']\s*:\s*["\'](20\d{2}-\d{2}-\d{2})["\']'
    r'[^{}]*["\'](?:avg|average|price|value|y)["\']\s*:\s*(\d{2,4}(?:\.\d+)?)[^{}]*\}'
)
ISO_PAIR_RE = re.compile(
    r'\[\s*["\'](20\d{2}-\d{2}-\d{2})["\']\s*,\s*(\d{2,4}(?:\.\d+)?)\s*(?:,\s*\d+(?:\.\d+)?\s*)?\]'
)


def end_of_month(ym: str) -> str:
    y, m = map(int, ym.split("-"))
    last_day = calendar.monthrange(y, m)[1]
    return f"{y:04d}-{m:02d}-{last_day:02d}"


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(DEFAULT_HEADERS)
    return s


def fetch_with_retry(
    session: requests.Session, url: str, max_retries: int = 3, timeout: int = 25
) -> requests.Response:
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                wait = 3.0 * attempt + random.uniform(0.5, 1.5)
                print(
                    f"  [HTTP {resp.status_code}] retry {attempt}/{max_retries} "
                    f"dalam {wait:.1f}s -> {url}"
                )
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_err = exc
            wait = 2.5 * attempt
            print(f"  [ERR] {exc} (retry {attempt}/{max_retries} dalam {wait:.1f}s)")
            time.sleep(wait)
    raise RuntimeError(f"Gagal mengambil {url}: {last_err}")


# Scraper / Parser Pangoly (32GB DDR5)
def _extract_pangoly_from_text(raw_text: str) -> List[Tuple[date, float]]:
    """Coba 4 pola umum data grafik JS/JSON untuk mengekstrak (tanggal, harga USD)."""
    # Strategi 1: Array [[timestamp, avg], ...] atau [[timestamp, min, max], ...]
    candidates = []
    for match in JS_TS_ARRAY_RE.findall(raw_text):
        cleaned = re.sub(r",\s*\]", "]", match)
        try:
            arr = json.loads(cleaned)
        except json.JSONDecodeError:
            continue
        if not arr or not isinstance(arr[0], list):
            continue
        sample_ts = arr[0][0]
        if MIN_TS_SEC * 1000 <= sample_ts <= MAX_TS_SEC * 1000:
            divisor = 1000.0
        elif MIN_TS_SEC <= sample_ts <= MAX_TS_SEC:
            divisor = 1.0
        else:
            continue
        cols = len(arr[0])
        candidates.append((cols, len(arr), divisor, arr))

    if candidates:
        two_col = [c for c in candidates if c[0] == 2]
        chosen = max(two_col, key=lambda c: c[1]) if two_col else max(candidates, key=lambda c: c[1])
        cols, _, divisor, arr = chosen
        rows: List[Tuple[date, float]] = []
        for pt in arr:
            dt = datetime.fromtimestamp(float(pt[0]) / divisor, tz=timezone.utc).date()
            val = float(pt[1]) if cols == 2 else (float(pt[1]) + float(pt[2])) / 2.0
            if 10.0 <= val <= 5000.0:
                rows.append((dt, val))
        if len(rows) >= 10:
            note = "2-kolom avg" if cols == 2 else "titik tengah 3-kolom (cek manual!)"
            print(f"[Pangoly] Strategi 1 berhasil ({note}, {len(rows)} baris).")
            return rows

    # Strategi 2: Format Google Charts new Date(YYYY, M_0idx, D), avg
    g_matches = GCHART_DATE_RE.findall(raw_text)
    if len(g_matches) >= 10:
        rows = []
        for y, m0, d, val in g_matches:
            try:
                dt = date(int(y), int(m0) + 1, int(d))
                v = float(val)
                if date(2021, 1, 1) <= dt <= date(2028, 1, 1) and 10.0 <= v <= 5000.0:
                    rows.append((dt, v))
            except ValueError:
                continue
        if len(rows) >= 10:
            print(f"[Pangoly] Strategi 2 (Date 0-indexed) berhasil ({len(rows)} baris).")
            return rows

    # Strategi 3: Object JSON {"date": "YYYY-MM-DD", "avg/price/value": 123.45}
    d_matches = ISO_DICT_RE.findall(raw_text)
    if len(d_matches) >= 10:
        rows = [
            (datetime.strptime(ds, "%Y-%m-%d").date(), float(val))
            for ds, val in d_matches
            if 10.0 <= float(val) <= 5000.0
        ]
        if len(rows) >= 10:
            print(f"[Pangoly] Strategi 3 (JSON dict) berhasil ({len(rows)} baris).")
            return rows

    # Strategi 4: Pasangan array ["YYYY-MM-DD", 123.45]
    p_matches = ISO_PAIR_RE.findall(raw_text)
    if len(p_matches) >= 10:
        rows = [
            (datetime.strptime(ds, "%Y-%m-%d").date(), float(val))
            for ds, val in p_matches
            if 10.0 <= float(val) <= 5000.0
        ]
        if len(rows) >= 10:
            print(f"[Pangoly] Strategi 4 (ISO array) berhasil ({len(rows)} baris).")
            return rows

    return []


def run_pangoly(
    pangoly_file: Optional[str] = None,
    start_date: str = "2022-05-01",
    end_date: str = "2026-12-31",
) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if pangoly_file:
        p = Path(pangoly_file)
        if not p.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {p}")
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
            df.columns = [c.strip().lower() for c in df.columns]
            date_col = next((c for c in df.columns if "date" in c or "tgl" in c), df.columns[0])
            price_col = next(
                (c for c in df.columns if "avg" in c or "price" in c or "usd" in c),
                df.columns[1],
            )
            out = pd.DataFrame({
                "date": pd.to_datetime(df[date_col], errors="coerce"),
                "avg_price_usd": pd.to_numeric(df[price_col], errors="coerce"),
            }).dropna()
            out = out[(out["date"] >= pd.Timestamp(start_date)) & (out["date"] <= pd.Timestamp(end_date))]
            out = out.groupby("date", as_index=False)["avg_price_usd"].mean().sort_values("date")
            out["date"] = out["date"].dt.strftime("%Y-%m-%d")
            out["avg_price_usd"] = out["avg_price_usd"].round(2)
            out.to_csv(PANGOLY_CSV, index=False)
            print(f"[Pangoly] Disimpan dari CSV -> {PANGOLY_CSV} ({len(out)} baris).")
            return
        raw_text = p.read_text(encoding="utf-8", errors="ignore")
        print(f"[Pangoly] Membaca file lokal: {p}")
    else:
        print(f"[Pangoly] Mengunduh {PANGOLY_URL} ...")
        session = make_session()
        resp = fetch_with_retry(session, PANGOLY_URL)
        raw_text = resp.text

    rows = _extract_pangoly_from_text(raw_text)
    if not rows:
        PANGOLY_DEBUG_HTML.write_text(raw_text, encoding="utf-8")
        print(
            "\n[Pangoly] Gagal mengekstrak deret harga secara otomatis.\n"
            f"HTML mentah disimpan ke: {PANGOLY_DEBUG_HTML}\n"
            "Kemungkinan data grafik dimuat lewat XHR/API terpisah atau dilindungi Cloudflare.\n"
            "Fallback via browser:\n"
            "  1) Buka https://pangoly.com/en/price-trends/ram/32gb-ddr5?r=US di browser.\n"
            "  2) Tekan F12 -> tab Network -> filter Fetch/XHR lalu reload.\n"
            "  3) Simpan respons JSON berisi tanggal & harga ke data/pangoly_raw.json\n"
            "     (atau Ctrl+S halaman ke data/pangoly_page.html).\n"
            "  4) Jalankan: python scrape_data.py pangoly --pangoly-file data/pangoly_raw.json\n"
        )
        return

    df = pd.DataFrame(rows, columns=["date", "avg_price_usd"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.groupby("date", as_index=False)["avg_price_usd"].mean()
    df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]
    df = df.sort_values("date").reset_index(drop=True)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["avg_price_usd"] = df["avg_price_usd"].round(2)
    df.to_csv(PANGOLY_CSV, index=False)
    print(
        f"[Pangoly] Selesai -> {PANGOLY_CSV} | {len(df)} hari "
        f"({df['date'].min()} s.d. {df['date'].max()})"
    )


# Scraper TechPowerUp News Archive
def generate_months(start_ym: str, end_ym: str) -> List[Tuple[int, int, str]]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    result: List[Tuple[int, int, str]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        result.append((y, m, f"{m:02d}{y % 100:02d}"))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return result


def parse_tpu_date(text: str) -> Optional[date]:
    m = TPU_DATE_RE.search(text)
    if not m:
        return None
    mon = m.group(1)[:3].title()
    try:
        return datetime.strptime(f"{mon} {int(m.group(2))} {m.group(3)}", "%b %d %Y").date()
    except ValueError:
        return None


def clean_tpu_summary(full_text: str, title: str) -> str:
    s = re.sub(r"\s+", " ", full_text).strip()
    s = s.replace(title, "", 1).strip()
    s = re.sub(r"\s*Read\s+full\s+story\.?\s*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(
        r"^(?:Press\s+Release\s+|Sponsored\s+)?by\s+.{1,80}?\b\d{1,2}:\d{2}\b\s*"
        r"(?:Discuss\s*\(\d+\s*Comments?\)\s*)?",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    s = re.sub(r"^Discuss\s*\(\d+\s*Comments?\)\s*", "", s, flags=re.IGNORECASE).strip()
    return s


def is_relevant_article(title: str, summary: str) -> bool:
    combined = f"{title} {summary}"
    if PRIMARY_KW.search(combined):
        return True
    if CONTEXT_ENTITY_KW.search(combined) and CONTEXT_TOPIC_KW.search(combined):
        return True
    return False


def parse_tpu_archive_html(html_text: str, fallback_ym: Tuple[int, int]) -> List[dict]:
    soup = BeautifulSoup(html_text, "lxml")
    records: List[dict] = []
    seen_hrefs = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].split("?")[0].split("#")[0]
        if not TPU_NEWS_HREF_RE.match(href) or href in seen_hrefs:
            continue
        title = " ".join(a.get_text(" ", strip=True).split())
        if len(title) < 10:
            continue

        # Cari kontainer berita terdekat tanpa bergantung pada satu class CSS spesifik
        container = a.find_parent("article")
        if container is None:
            cand = a.parent
            while cand is not None and cand.name not in ("body", "html"):
                txt = cand.get_text(" ", strip=True)
                if TPU_DATE_RE.search(txt) and len(txt) > len(title) + 20:
                    container = cand
                    break
                cand = cand.parent
        if container is None:
            continue

        full_text = " ".join(container.get_text(" ", strip=True).split())
        # Buang postingan bersponsor dan kartu ulasan produk ("Today's Reviews")
        if re.search(r"\bSponsored\s+by\b", full_text, re.IGNORECASE):
            continue
        if re.search(r"\bRead\s+Review\b", full_text, re.IGNORECASE):
            continue
        if len(full_text) > 5000:
            continue

        pub_date = parse_tpu_date(full_text) or date(fallback_ym[0], fallback_ym[1], 1)
        summary = clean_tpu_summary(full_text, title)
        seen_hrefs.add(href)
        records.append({
            "date": pub_date.isoformat(),
            "title": title,
            "summary": summary,
            "url": f"https://www.techpowerup.com{href}",
            "relevant": is_relevant_article(title, summary),
        })

    return records


def run_tpu(
    start_ym: str = "2022-05",
    end_ym: str = "2026-12",
    delay: float = 2.0,
    use_cache: bool = True,
) -> None:
    TPU_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()
    months = generate_months(start_ym, end_ym)
    all_records: List[dict] = []

    print(f"[TPU] Memproses {len(months)} bulan ({start_ym} s.d. {end_ym}) ...")
    for idx, (y, m, mmyy) in enumerate(months, start=1):
        cache_path = TPU_CACHE_DIR / f"tpu_{mmyy}.html"
        if use_cache and cache_path.exists() and cache_path.stat().st_size > 1000:
            html_text = cache_path.read_text(encoding="utf-8", errors="ignore")
            src = "cache"
        else:
            url = TPU_ARCHIVE_URL.format(mmyy=mmyy)
            resp = fetch_with_retry(session, url)
            html_text = resp.text
            cache_path.write_text(html_text, encoding="utf-8")
            src = "web"
            if idx < len(months):
                time.sleep(delay + random.uniform(0.2, 0.8))

        recs = parse_tpu_archive_html(html_text, (y, m))
        rel_cnt = sum(1 for r in recs if r["relevant"])
        print(f"  [{idx:02d}/{len(months)}] {y}-{m:02d} ({src}) -> {len(recs)} berita, {rel_cnt} relevan")
        all_records.extend(recs)

    df_all = pd.DataFrame(all_records)
    if df_all.empty:
        print("[TPU] Tidak ada berita terambil. Inspeksi file di data/cache_tpu/ secara manual.")
        return

    df_all = df_all.drop_duplicates(subset=["url"]).sort_values("date").reset_index(drop=True)
    df_all.to_csv(TPU_ALL_CSV, index=False)

    df_rel = df_all[df_all["relevant"]].drop(columns=["relevant"]).reset_index(drop=True)
    df_rel.to_csv(TPU_FILTERED_CSV, index=False)

    print(
        f"[TPU] Selesai -> total={len(df_all)} ({TPU_ALL_CSV}), "
        f"relevan={len(df_rel)} ({TPU_FILTERED_CSV})"
    )



# Bagian 3: Penyelarasan Dataset Mingguan Seragam
def run_align() -> None:
    if not PANGOLY_CSV.exists():
        raise FileNotFoundError(f"Belum ada {PANGOLY_CSV}. Jalankan subcommand 'pangoly' dulu.")
    if not TPU_FILTERED_CSV.exists():
        raise FileNotFoundError(f"Belum ada {TPU_FILTERED_CSV}. Jalankan subcommand 'tpu' dulu.")

    prices = pd.read_csv(PANGOLY_CSV)
    prices["date"] = pd.to_datetime(prices["date"])
    prices["avg_price_usd"] = pd.to_numeric(prices["avg_price_usd"], errors="coerce")
    prices = prices.dropna(subset=["date", "avg_price_usd"])
    prices["week_end"] = prices["date"].dt.to_period("W-SUN").dt.end_time.dt.normalize()

    news = pd.read_csv(TPU_FILTERED_CSV)
    news["date"] = pd.to_datetime(news["date"])
    news["title"] = news["title"].fillna("").astype(str).str.strip()
    news["summary"] = news["summary"].fillna("").astype(str).str.strip()
    news["week_end"] = news["date"].dt.to_period("W-SUN").dt.end_time.dt.normalize()

    full_weeks = pd.date_range(
        prices["week_end"].min(),
        prices["week_end"].max(),
        freq="W-SUN",
    )

    weekly_price = (
        prices.groupby("week_end")["avg_price_usd"]
        .mean()
        .reindex(full_weeks)
    )
    price_interpolated = weekly_price.isna()
    weekly_price = weekly_price.interpolate(method="linear").bfill().ffill()

    news["doc_piece"] = (news["title"] + ". " + news["summary"]).str.strip()
    weekly_news = (
        news.groupby("week_end")
        .agg(
            news_count=("title", "count"),
            titles=("title", lambda s: " | ".join(s)),
            news_text=("doc_piece", lambda s: " ".join(s)),
        )
        .reindex(full_weeks)
    )
    weekly_news["news_count"] = weekly_news["news_count"].fillna(0).astype(int)
    weekly_news["titles"] = weekly_news["titles"].fillna("")
    weekly_news["news_text"] = weekly_news["news_text"].fillna("")

    aligned = pd.DataFrame({
        "t": range(1, len(full_weeks) + 1),
        "week_start": (full_weeks - pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
        "week_end": full_weeks.strftime("%Y-%m-%d"),
        "avg_price_usd": weekly_price.values.round(2),
        "price_interpolated": price_interpolated.values,
        "news_count": weekly_news["news_count"].values,
        "titles": weekly_news["titles"].values,
        "news_text": weekly_news["news_text"].values,
    })
    aligned.to_csv(WEEKLY_CSV, index=False)

    empty_weeks = int((aligned["news_count"] == 0).sum())
    interp_weeks = int(aligned["price_interpolated"].sum())
    print(
        f"[Align] Selesai -> {WEEKLY_CSV}\n"
        f"  Total periode N    : {len(aligned)} minggu "
        f"({aligned['week_start'].iloc[0]} s.d. {aligned['week_end'].iloc[-1]})\n"
        f"  Harga interpolasi  : {interp_weeks} minggu\n"
        f"  Minggu tanpa berita: {empty_weeks} minggu ({empty_weeks / len(aligned) * 100:.1f}%)\n"
        f"  Total berita masuk : {int(aligned['news_count'].sum())} artikel"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scraper Pangoly 32GB DDR5 & TechPowerUp News Archive"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pan = sub.add_parser("pangoly", help="Scrape/parse data harga 32GB DDR5 dari Pangoly")
    p_pan.add_argument("--pangoly-file", type=str, default=None, help="Path lokal (.html/.json/.csv)")
    p_pan.add_argument("--start", type=str, default="2022-05-01")
    p_pan.add_argument("--end", type=str, default="2026-12-31")

    p_tpu = sub.add_parser("tpu", help="Scrape TechPowerUp News Archive per bulan")
    p_tpu.add_argument("--start", type=str, default="2022-05")
    p_tpu.add_argument("--end", type=str, default="2026-12")
    p_tpu.add_argument("--delay", type=float, default=2.0, help="Jeda antar request (detik)")
    p_tpu.add_argument("--no-cache", action="store_true", help="Unduh ulang meski cache ada")

    sub.add_parser("align", help="Gabungkan harga & berita ke CSV mingguan")

    p_all = sub.add_parser("all", help="Jalankan pangoly -> tpu -> align")
    p_all.add_argument("--pangoly-file", type=str, default=None)
    p_all.add_argument("--start", type=str, default="2022-05")
    p_all.add_argument("--end", type=str, default="2026-12")
    p_all.add_argument("--delay", type=float, default=2.0)
    p_all.add_argument("--no-cache", action="store_true")

    args = parser.parse_args()
    if args.cmd == "pangoly":
        run_pangoly(args.pangoly_file, args.start, args.end)
    elif args.cmd == "tpu":
        run_tpu(args.start, args.end, args.delay, use_cache=not args.no_cache)
    elif args.cmd == "align":
        run_align()
    elif args.cmd == "all":
        run_pangoly(args.pangoly_file, f"{args.start}-01", end_of_month(args.end))
        run_tpu(args.start, args.end, args.delay, use_cache=not args.no_cache)
        if PANGOLY_CSV.exists() and TPU_FILTERED_CSV.exists():
            run_align()


if __name__ == "__main__":
    main()