"""Download historical 1-minute OHLCV data from Barchart.com in <=20,000-row chunks
using Playwright, then merge and normalize into rth_open_backtest CSV schema.

Usage:
    # 1. Re-merge existing IWM chunks without opening the browser:
    python download_barchart_1m.py --symbols IWM --merge-only

    # 2. Download SPY and QQQ in a single browser session (2023-10-02 to 2026-12-29):
    python download_barchart_1m.py --symbols SPY QQQ

    # 3. Single symbol with custom date range or timezone:
    python download_barchart_1m.py --symbols IWM --start 2023-10-02 --end 2026-12-29
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

DEFAULT_SYMBOLS = ["IWM"]
DEFAULT_START = "2023-10-02"
DEFAULT_END = "2026-12-29"
DEFAULT_CHUNK_CALENDAR_DAYS = 45  # ~31 trading days (~12,100 RTH 1m bars; safe under 20,000 cap)
ROW_CAP_SPLIT_THRESHOLD = 19_500  # Auto-bisect chunk if rows approach Barchart's 20,000 cap
DEFAULT_SOURCE_TZ = "America/New_York"
DEFAULT_DELAY_SEC = 3.0

BARCHART_ETF_URL = "https://www.barchart.com/etfs-funds/quotes/{symbol}/historical-download"
BARCHART_STOCK_URL = "https://www.barchart.com/stocks/quotes/{symbol}/historical-download"

TIMESTAMP_FORMATS = (
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %I:%M %p",
    "%m/%d/%Y %I:%M:%S %p",
    "%Y-%m-%d %I:%M %p",
    "%Y-%m-%d %I:%M:%S %p",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%m/%d/%y %H:%M",
    "%m/%d/%y %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d %H:%M:%S",
)

TZ_SUFFIX_MAP = {
    "ET": "America/New_York",
    "EST": "America/New_York",
    "EDT": "America/New_York",
    "CT": "America/Chicago",
    "CST": "America/Chicago",
    "CDT": "America/Chicago",
    "MT": "America/Denver",
    "MST": "America/Denver",
    "MDT": "America/Denver",
    "PT": "America/Los_Angeles",
    "PST": "America/Los_Angeles",
    "PDT": "America/Los_Angeles",
    "UTC": "UTC",
    "GMT": "UTC",
}

TZ_SUFFIX_RE = re.compile(
    r"\s+(ET|EST|EDT|CT|CST|CDT|MT|MST|MDT|PT|PST|PDT|UTC|GMT)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DateChunk:
    start: date
    end: date

    @property
    def filename(self) -> str:
        return f"{self.start.isoformat()}_to_{self.end.isoformat()}.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Automate chunked 1-minute OHLCV downloads from Barchart.com via Playwright "
            "and merge into normalized UTC CSVs."
        )
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="One or more ticker symbols (e.g. --symbols SPY QQQ). Defaults to IWM.",
    )
    parser.add_argument(
        "--symbol",
        default=None,
        help="Alias for a single ticker symbol (deprecated; prefer --symbols).",
    )
    parser.add_argument(
        "--asset-type",
        choices=("etf", "stock"),
        default="etf",
        help="Barchart URL path segment: etf or stock (default: etf)",
    )
    parser.add_argument("--start", default=DEFAULT_START, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=DEFAULT_END, help="End date YYYY-MM-DD")
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=DEFAULT_CHUNK_CALENDAR_DAYS,
        help="Calendar days per download chunk (default: 45; use 20 for extended hours)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY_SEC,
        help="Seconds to pause between downloads (default: 3.0)",
    )
    parser.add_argument(
        "--source-tz",
        default=DEFAULT_SOURCE_TZ,
        help="Timezone of Barchart CSV timestamps when no TZ suffix is present "
        "(default: America/New_York)",
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=None,
        help="Override chunks directory (only valid for a single symbol)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override merged output CSV path (only valid for a single symbol)",
    )
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=Path.home() / ".barchart_playwright_profile",
        help="Persistent Chromium profile directory so your login persists across runs",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip browser downloads and only merge existing CSV chunks",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download chunks even if their CSV file already exists",
    )
    return parser.parse_args()


def build_chunks(start: date, end: date, chunk_days: int) -> list[DateChunk]:
    if end < start:
        raise ValueError(f"end date {end} is before start date {start}")
    if chunk_days < 1:
        raise ValueError("chunk_days must be >= 1")

    chunks: list[DateChunk] = []
    cursor = start
    step = timedelta(days=chunk_days - 1)
    while cursor <= end:
        chunk_end = min(cursor + step, end)
        chunks.append(DateChunk(start=cursor, end=chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def count_data_rows(csv_path: Path) -> int:
    """Count valid OHLCV rows in a Barchart CSV (excluding header and footer lines)."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return 0
    count = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return 0
        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if not first or first.lower().startswith("downloaded from barchart"):
                continue
            count += 1
    return count


def _redact_debug_input_value(
    input_type: str | None,
    name: str | None,
    elem_id: str | None,
    placeholder: str | None,
    raw_value: str | None,
) -> str:
    """Return date-like text values for debug logs while redacting secrets and non-dates."""
    val = raw_value or ""
    norm_type = (input_type or "text").strip().lower()
    meta_blob = " ".join(
        part.lower() for part in (norm_type, name or "", elem_id or "", placeholder or "")
    )
    sensitive_tokens = (
        "pass",
        "pwd",
        "secret",
        "token",
        "auth",
        "email",
        "user",
        "login",
        "key",
    )
    if norm_type not in ("text", "date", "search") or any(
        tok in meta_blob for tok in sensitive_tokens
    ):
        return "<REDACTED>"
    stripped = val.strip()
    if not stripped:
        return ""
    if not re.match(r"^(\d{2}/\d{2}/\d{4}|\d{4}-\d{2}-\d{2})$", stripped):
        return "<REDACTED>"
    return stripped


def _find_date_inputs(page: Any) -> tuple[Any, Any]:
    """Locate Start Date and End Date inputs on Barchart's Historical Data Download form."""
    start_selectors = [
        'input[name*="start" i]',
        'input[id*="start" i]',
        'input[placeholder*="start" i]',
        'input[aria-label*="start" i]',
        'input[ng-model*="start" i]',
        'input[formcontrolname*="start" i]',
    ]
    end_selectors = [
        'input[name*="end" i]',
        'input[id*="end" i]',
        'input[placeholder*="end" i]',
        'input[aria-label*="end" i]',
        'input[ng-model*="end" i]',
        'input[formcontrolname*="end" i]',
    ]

    for s_sel in start_selectors:
        s_loc = page.locator(s_sel).filter(has_not=page.locator('[type="hidden"]'))
        if s_loc.count() >= 1 and s_loc.first.is_visible():
            for e_sel in end_selectors:
                e_loc = page.locator(e_sel).filter(has_not=page.locator('[type="hidden"]'))
                if e_loc.count() >= 1 and e_loc.first.is_visible():
                    return s_loc.first, e_loc.first

    all_inputs = page.locator("input:visible")
    date_like: list[Any] = []
    for idx in range(all_inputs.count()):
        loc = all_inputs.nth(idx)
        safe_val = _redact_debug_input_value(
            loc.get_attribute("type"),
            loc.get_attribute("name"),
            loc.get_attribute("id"),
            loc.get_attribute("placeholder"),
            loc.input_value(),
        )
        if safe_val and safe_val != "<REDACTED>":
            date_like.append(loc)
    if len(date_like) >= 2:
        return date_like[0], date_like[1]

    print("\n[DEBUG] Could not auto-detect Start/End date inputs. Visible inputs found:")
    for idx in range(all_inputs.count()):
        loc = all_inputs.nth(idx)
        input_type = loc.get_attribute("type")
        name = loc.get_attribute("name")
        elem_id = loc.get_attribute("id")
        placeholder = loc.get_attribute("placeholder")
        safe_val = _redact_debug_input_value(
            input_type,
            name,
            elem_id,
            placeholder,
            loc.input_value(),
        )
        print(
            f"  [{idx}] type={input_type!r} "
            f"name={name!r} "
            f"id={elem_id!r} "
            f"placeholder={placeholder!r} "
            f"value={safe_val!r}"
        )
    raise RuntimeError(
        "Unable to locate Start Date and End Date inputs on the Barchart download form."
    )


def _find_download_button(page: Any) -> Any:
    """Locate the main Download button inside the historical data form."""
    candidates = [
        'button:has-text("Download"):visible',
        'a.bc-button:has-text("Download"):visible',
        'input[type="submit"][value*="Download" i]:visible',
        'a:has-text("Download"):visible',
    ]
    for sel in candidates:
        loc = page.locator(sel)
        if loc.count() >= 1:
            for idx in range(loc.count()):
                item = loc.nth(idx)
                text = (item.inner_text() or "").strip().lower()
                if text == "download":
                    return item
            return loc.first
    raise RuntimeError("Unable to locate the Download button on the Barchart page.")


def _set_date_input(locator: Any, target_date: date) -> None:
    """Fill a Barchart date field (supporting both MM/DD/YYYY text inputs and type='date')."""
    input_type = (locator.get_attribute("type") or "text").lower()
    current_val = (locator.input_value() or "").strip()

    if input_type == "date" or re.match(r"^\d{4}-\d{2}-\d{2}$", current_val):
        formatted = target_date.strftime("%Y-%m-%d")
    else:
        formatted = target_date.strftime("%m/%d/%Y")

    locator.evaluate("el => el.removeAttribute('readonly')")
    locator.click()
    locator.press("Control+A")
    locator.fill(formatted)
    locator.evaluate(
        """(el, val) => {
            el.value = val;
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
            el.dispatchEvent(new Event('blur', { bubbles: true }));
        }""",
        formatted,
    )
    locator.press("Tab")


def _try_select_1m_intraday(page: Any) -> None:
    """Best-effort attempt to pre-select Intraday -> 1 Minute and Ascending order."""
    selects = page.locator("select:visible")
    for idx in range(selects.count()):
        sel = selects.nth(idx)
        options = [o.strip() for o in sel.locator("option").all_inner_texts()]
        lower_opts = [o.lower() for o in options]
        if any("intraday" in o for o in lower_opts):
            match = next(o for o in options if "intraday" in o.lower())
            sel.select_option(label=match)
            page.wait_for_timeout(400)
        elif any("1 minute" in o or "1-minute" in o for o in lower_opts):
            match = next(o for o in options if "1 minute" in o.lower() or "1-minute" in o.lower())
            sel.select_option(label=match)
            page.wait_for_timeout(300)
        elif any("ascending" in o for o in lower_opts):
            match = next(o for o in options if "ascending" in o.lower())
            sel.select_option(label=match)
            page.wait_for_timeout(200)


def _download_symbol_on_page(
    page: Any,
    symbol: str,
    target_url: str,
    start: date,
    end: date,
    chunk_days: int,
    chunks_dir: Path,
    delay_sec: float,
    overwrite: bool,
    prompt_user: bool,
) -> None:
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    chunks_dir.mkdir(parents=True, exist_ok=True)
    queue: deque[DateChunk] = deque(build_chunks(start, end, chunk_days))
    print(f"\n[{symbol}] Prepared {len(queue)} chunks ({start} to {end}, {chunk_days}d each).")

    page.goto(target_url, wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_timeout(1_500)

    if prompt_user:
        print("\n" + "=" * 72)
        print("ACTION REQUIRED IN THE CHROMIUM WINDOW:")
        print(f"  1. Confirm you are logged into Barchart (page: {target_url}).")
        print(f"  2. Confirm the form for {symbol} is set to:")
        print("     Data Type = Intraday, Interval = 1 Minute, Order = Ascending.")
        print("  3. Press ENTER here to start automated downloads.")
        print("=" * 72)
        input("\nPress ENTER once ready...")
    else:
        print(f"[{symbol}] Loaded {target_url}; selecting Intraday -> 1 Minute -> Ascending...")

    try:
        _try_select_1m_intraday(page)
    except Exception as exc:
        print(
            f"  [WARN] Auto-select 1m intraday dropdown failed for {symbol}: "
            f"{type(exc).__name__}"
        )
    page.wait_for_timeout(600)

    start_input, end_input = _find_date_inputs(page)
    download_btn = _find_download_button(page)

    completed = 0
    while queue:
        chunk = queue.popleft()
        dest = chunks_dir / chunk.filename

        if dest.exists() and not overwrite:
            existing_rows = count_data_rows(dest)
            if 0 < existing_rows < ROW_CAP_SPLIT_THRESHOLD:
                print(f"[{symbol} SKIP] {chunk.filename} ({existing_rows:,} rows already saved)")
                completed += 1
                continue

        print(f"[{symbol} GET ] {chunk.start} -> {chunk.end} ...", end=" ", flush=True)
        _set_date_input(start_input, chunk.start)
        page.wait_for_timeout(250)
        _set_date_input(end_input, chunk.end)
        page.wait_for_timeout(350)

        try:
            with page.expect_download(timeout=60_000) as dl_info:
                download_btn.click()
            download = dl_info.value
            download.save_as(str(dest))
        except PlaywrightTimeoutError:
            print("TIMEOUT (no file download triggered).")
            print(
                "  Check the browser window for a rate-limit banner, login prompt, "
                "or 'No data found' message."
            )
            ans = input("  Press ENTER to retry this chunk, or type 'skip' / 'quit': ").strip()
            if ans.lower() == "quit":
                break
            if ans.lower() != "skip":
                queue.appendleft(chunk)
            continue

        rows = count_data_rows(dest)
        print(f"saved {rows:,} rows -> {dest.name}")

        if rows >= ROW_CAP_SPLIT_THRESHOLD and chunk.start < chunk.end:
            mid = chunk.start + (chunk.end - chunk.start) // 2
            left = DateChunk(chunk.start, mid)
            right = DateChunk(mid + timedelta(days=1), chunk.end)
            print(
                f"  [WARN] {rows:,} rows hit cap threshold ({ROW_CAP_SPLIT_THRESHOLD:,}). "
                f"Splitting into {left.start}..{left.end} and {right.start}..{right.end}."
            )
            dest.unlink(missing_ok=True)
            queue.appendleft(right)
            queue.appendleft(left)
        else:
            completed += 1

        time.sleep(delay_sec)

    print(f"[{symbol}] Download phase finished ({completed} chunks in {chunks_dir}).")


def download_symbols(
    symbols: list[str],
    asset_type: str,
    start: date,
    end: date,
    chunk_days: int,
    chunks_dirs: dict[str, Path],
    profile_dir: Path,
    delay_sec: float,
    overwrite: bool,
) -> None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print(
            "Playwright is not installed in this Python environment.\n"
            "Install it with:\n"
            "    pip install playwright\n"
            "    playwright install chromium",
            file=sys.stderr,
        )
        sys.exit(1)

    profile_dir.mkdir(parents=True, exist_ok=True)
    url_template = BARCHART_ETF_URL if asset_type == "etf" else BARCHART_STOCK_URL

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
            accept_downloads=True,
            viewport={"width": 1400, "height": 950},
        )
        page = context.pages[0] if context.pages else context.new_page()

        for idx, sym in enumerate(symbols):
            target_url = url_template.format(symbol=sym)
            _download_symbol_on_page(
                page=page,
                symbol=sym,
                target_url=target_url,
                start=start,
                end=end,
                chunk_days=chunk_days,
                chunks_dir=chunks_dirs[sym],
                delay_sec=delay_sec,
                overwrite=overwrite,
                prompt_user=(idx == 0),
            )

        context.close()


def _parse_timestamp(raw: str, default_tz: ZoneInfo) -> datetime:
    cleaned = raw.strip().strip('"').strip()
    tz = default_tz

    # Check for trailing timezone abbreviation such as "ET", "CT", "EST", "CDT"
    tz_match = TZ_SUFFIX_RE.search(cleaned)
    if tz_match:
        tz_key = tz_match.group(1).upper()
        tz = ZoneInfo(TZ_SUFFIX_MAP[tz_key])
        cleaned = cleaned[: tz_match.start()].strip()

    # Handle ISO strings that already contain an explicit offset or Z
    if "T" in cleaned and (cleaned.endswith("Z") or "+" in cleaned[10:] or "-" in cleaned[10:]):
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        return dt.astimezone(UTC)

    for fmt in TIMESTAMP_FORMATS:
        try:
            naive = datetime.strptime(cleaned, fmt)
            return naive.replace(tzinfo=tz).astimezone(UTC)
        except ValueError:
            continue

    # Fallback: pandas flexible parser (handles single-digit months/hours, etc.)
    try:
        import pandas as pd

        ts = pd.to_datetime(cleaned, errors="raise")
        if ts.tzinfo is None:
            ts = ts.tz_localize(tz)
        return ts.tz_convert(UTC).to_pydatetime()
    except Exception as exc:
        raise ValueError(f"Unrecognized timestamp format: {raw!r}") from exc


def _clean_float(raw: str | None) -> str:
    val = (raw or "").strip().strip('"').replace(",", "")
    if not val or val.lower() in ("n/a", "na", "null", "none", "-"):
        raise ValueError(f"Missing numeric value: {raw!r}")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite numeric value: {raw!r}")
    return str(num)


def _locate_header_and_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read a CSV file, skipping any preamble lines before the OHLC header row."""
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        all_rows = list(csv.reader(fh))

    for idx, row in enumerate(all_rows[:15]):
        norm = {cell.strip().lower() for cell in row if cell}
        if {"open", "high", "low"}.issubset(norm):
            return [c.strip() for c in row], all_rows[idx + 1 :]

    if all_rows:
        return [c.strip() for c in all_rows[0]], all_rows[1:]
    return [], []


def _resolve_columns(headers: list[str]) -> dict[str, int] | None:
    """Map logical OHLCV fields to 0-based column indices."""
    norm = {h.strip().lower(): i for i, h in enumerate(headers) if h}

    def pick(*candidates: str) -> int | None:
        for cand in candidates:
            if cand in norm:
                return norm[cand]
        # Prefix/substring fallback (e.g. "time (et)", "date/time (ct)")
        for cand in candidates:
            for key, idx in norm.items():
                if key.startswith(cand):
                    return idx
        return None

    open_idx = pick("open")
    high_idx = pick("high")
    low_idx = pick("low")
    close_idx = pick("latest", "last", "close", "price", "adj close")
    vol_idx = pick("volume", "vol")

    # Either a single combined timestamp column or separate Date + Time columns
    single_ts_idx = pick(
        "time",
        "timestamp",
        "date time",
        "datetime",
        "date/time",
        "date_time",
        "bar time",
    )
    date_only_idx = pick("date", "trade date", "trading day")
    time_only_idx = norm.get("time")

    if open_idx is None or high_idx is None or low_idx is None or close_idx is None:
        return None

    result: dict[str, int] = {
        "open": open_idx,
        "high": high_idx,
        "low": low_idx,
        "close": close_idx,
    }
    if vol_idx is not None:
        result["volume"] = vol_idx

    if date_only_idx is not None and time_only_idx is not None and date_only_idx != time_only_idx:
        result["date"] = date_only_idx
        result["time"] = time_only_idx
    elif single_ts_idx is not None:
        result["ts"] = single_ts_idx
    elif date_only_idx is not None:
        result["ts"] = date_only_idx
    else:
        return None

    return result


def merge_chunks(
    chunks_dir: Path,
    output_path: Path,
    start: date,
    end: date,
    source_tz_name: str,
) -> None:
    if not chunks_dir.exists():
        raise FileNotFoundError(f"Chunks directory not found: {chunks_dir}")

    csv_files = sorted(chunks_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No chunk CSV files found in {chunks_dir}")

    source_tz = ZoneInfo(source_tz_name)
    records: dict[datetime, tuple[str, str, str, str, str]] = {}
    skipped_rows = 0
    first_error: str | None = None

    for path in csv_files:
        headers, rows = _locate_header_and_rows(path)
        col_idx = _resolve_columns(headers)
        if col_idx is None:
            print(f"[WARN] Skipping {path.name}: unexpected headers {headers}")
            continue

        for row in rows:
            if not row:
                continue
            first_cell = row[0].strip()
            if not first_cell or first_cell.lower().startswith("downloaded from barchart"):
                continue

            try:
                if "date" in col_idx and "time" in col_idx:
                    raw_ts = f"{row[col_idx['date']].strip()} {row[col_idx['time']].strip()}"
                else:
                    raw_ts = row[col_idx["ts"]].strip()

                if not raw_ts or raw_ts.lower().startswith("downloaded from barchart"):
                    continue

                dt_utc = _parse_timestamp(raw_ts, source_tz)
                local_day = dt_utc.astimezone(source_tz).date()
                if local_day < start or local_day > end:
                    continue

                o = _clean_float(row[col_idx["open"]])
                h = _clean_float(row[col_idx["high"]])
                lo = _clean_float(row[col_idx["low"]])
                c = _clean_float(row[col_idx["close"]])
                v = _clean_float(row[col_idx["volume"]]) if "volume" in col_idx else "0.0"
                records[dt_utc] = (o, h, lo, c, v)
            except (ValueError, IndexError, KeyError, TypeError) as exc:
                skipped_rows += 1
                if first_error is None:
                    first_error = f"{path.name}: {exc} (row={row[:6]})"

    if not records:
        sample_path = csv_files[0]
        print(f"\n[DEBUG] Sample lines from {sample_path.name}:")
        with sample_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
            for i in range(5):
                line = fh.readline()
                if not line:
                    break
                print(f"  L{i + 1}: {line.rstrip()}")
        if first_error:
            print(f"[DEBUG] First parse error: {first_error}")
        raise RuntimeError("No valid OHLCV rows were parsed from the downloaded chunk CSVs.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        backup = output_path.with_suffix(output_path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(output_path, backup)
            print(f"[INFO] Backed up existing {output_path.name} -> {backup.name}")

    sorted_keys = sorted(records)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for dt_utc in sorted_keys:
            o, h, lo, c, v = records[dt_utc]
            writer.writerow([dt_utc.isoformat(), o, h, lo, c, v])

    trading_days = {dt.astimezone(source_tz).date() for dt in sorted_keys}
    print("\n" + "=" * 72)
    print(f"Merged CSV written: {output_path}")
    print(f"  Chunk files read : {len(csv_files)}")
    print(f"  Total unique bars: {len(sorted_keys):,}")
    print(f"  Trading days     : {len(trading_days):,}")
    print(f"  First bar (UTC)  : {sorted_keys[0].isoformat()}")
    print(f"  Last bar  (UTC)  : {sorted_keys[-1].isoformat()}")
    if skipped_rows:
        print(f"  Skipped bad rows : {skipped_rows:,}")
    print("=" * 72)


def main() -> None:
    args = parse_args()
    if args.symbols:
        symbols = [s.upper() for s in args.symbols]
    elif args.symbol:
        symbols = [args.symbol.upper()]
    else:
        symbols = list(DEFAULT_SYMBOLS)

    if len(symbols) > 1 and (args.chunks_dir or args.output):
        raise ValueError("--chunks-dir and --output can only be used with a single symbol.")

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    chunks_dirs = {
        sym: (args.chunks_dir or (Path("data") / "barchart_chunks" / f"{sym}_1m"))
        for sym in symbols
    }
    output_paths = {
        sym: (args.output or (Path("data") / "ohlcv_1m" / f"{sym}_1m.csv"))
        for sym in symbols
    }

    if not args.merge_only:
        download_symbols(
            symbols=symbols,
            asset_type=args.asset_type,
            start=start,
            end=end,
            chunk_days=args.chunk_days,
            chunks_dirs=chunks_dirs,
            profile_dir=args.profile_dir,
            delay_sec=args.delay,
            overwrite=args.overwrite,
        )

    for sym in symbols:
        merge_chunks(
            chunks_dir=chunks_dirs[sym],
            output_path=output_paths[sym],
            start=start,
            end=end,
            source_tz_name=args.source_tz,
        )


if __name__ == "__main__":
    main()
