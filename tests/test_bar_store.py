"""Interface-level tests for ``rth_backtest.bar_store``."""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

import download_barchart_1m
from rth_backtest.bar_store import (
    ET_TZ,
    SUPPORTED_TIMEFRAMES,
    RthBarStore,
    clean_ohlcv_bars,
    is_signed_internal_symbol,
    resample_ohlcv,
    validate_timeframe,
)
from tests.conftest import build_session_bars


def test_supported_timeframes_and_rejections() -> None:
    """Only 1m/5m/15m/30m/1h/1d are supported; 4h and 12h must be rejected."""
    for tf in SUPPORTED_TIMEFRAMES:
        assert validate_timeframe(tf) == tf
    for bad in ("4h", "12h", "2m", "1w"):
        with pytest.raises(ValueError, match="Unsupported timeframe"):
            validate_timeframe(bad)


def test_rth_vs_extended_hours_and_integrity_validation() -> None:
    """RTH filtering keeps 09:30-15:55 ET, extended mode keeps 18:00+ ET, corrupt bars drop."""
    ts_globex = datetime(2025, 6, 1, 18, 0, tzinfo=ET_TZ).astimezone(UTC)
    ts_pre = datetime(2025, 6, 2, 9, 25, tzinfo=ET_TZ).astimezone(UTC)
    ts_rth = datetime(2025, 6, 2, 9, 30, tzinfo=ET_TZ).astimezone(UTC)
    ts_post = datetime(2025, 6, 2, 16, 0, tzinfo=ET_TZ).astimezone(UTC)
    ts_bad_vol = datetime(2025, 6, 2, 10, 0, tzinfo=ET_TZ).astimezone(UTC)
    ts_bad_hl = datetime(2025, 6, 2, 10, 5, tzinfo=ET_TZ).astimezone(UTC)

    raw = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 101.0, 101.0, 101.0, 98.0],  # ts_bad_hl has high < low
            "low": [99.0, 99.0, 99.0, 99.0, 99.0, 102.0],
            "close": [100.5, 100.5, 100.5, 100.5, 100.5, 100.5],
            "volume": [500.0, 500.0, 1000.0, 500.0, -50.0, 1000.0],  # ts_bad_vol has volume < 0
        },
        index=pd.DatetimeIndex(
            [ts_globex, ts_pre, ts_rth, ts_post, ts_bad_vol, ts_bad_hl], name="timestamp"
        ),
    )

    rth_df = clean_ohlcv_bars(raw, timeframe="5m", rth_only=True)
    assert len(rth_df) == 1
    first_et = cast(pd.Timestamp, pd.DatetimeIndex(rth_df.index).tz_convert(ET_TZ)[0])
    assert first_et.to_pydatetime().time() == time(9, 30)

    ext_df = clean_ohlcv_bars(raw, timeframe="5m", rth_only=False)
    assert len(ext_df) == 4
    assert bool((ext_df["volume"] >= 0).all())
    assert bool((ext_df["high"] >= ext_df["low"]).all())


def test_bar_store_corrupt_empty_tolerance_and_dst_roundtrip(tmp_path: Path) -> None:
    """RthBarStore handles 0-byte/corrupt CSVs gracefully and preserves DST round-trips."""
    store = RthBarStore(tmp_path, timeframe="5m", rth_only=True)

    # 0-byte CSV
    (tmp_path / "EMPTY_5m.csv").write_text("", encoding="utf-8")
    assert store.load_symbol("EMPTY").empty

    # Corrupt rows mixed with 1 valid row
    (tmp_path / "CORRUPT_5m.csv").write_text(
        "timestamp,open,high,low,close,volume\n"
        "not-a-timestamp,100,101,99,100.5,1000\n"
        "2025-03-07T14:30:00+00:00,100,101,99,100.5,-50\n"
        "2025-03-07T14:35:00+00:00,100,98,102,100.5,1000\n"
        "2025-03-07T14:40:00+00:00,100,101,99,100.5,1000\n",
        encoding="utf-8",
    )
    corrupt_loaded = store.load_symbol("CORRUPT")
    assert len(corrupt_loaded) == 1
    assert float(corrupt_loaded["volume"].iloc[0]) == 1000.0

    # DST spring-forward round-trip: 2025-03-07 (EST, 14:30Z) and 2025-03-10 (EDT, 13:30Z).
    est_bar = build_session_bars("2025-03-07", [100.0], [101.0], [99.0], [100.5], [10_000.0])
    edt_bar = build_session_bars("2025-03-10", [101.0], [102.0], [100.0], [101.5], [10_000.0])
    store.save_symbol("DST", pd.concat([est_bar, edt_bar]))
    reloaded = store.load_symbol("DST", tz=ET_TZ)
    assert [ts.strftime("%H:%M") for ts in pd.DatetimeIndex(reloaded.index)] == ["09:30", "09:30"]
    assert [ts.strftime("%Y-%m-%d") for ts in pd.DatetimeIndex(reloaded.index)] == [
        "2025-03-07",
        "2025-03-10",
    ]

    # load_universe skips EMPTY and keeps valid files.
    universe = store.load_universe()
    assert set(universe.keys()) == {"CORRUPT", "DST"}


def test_deterministic_causal_resampling(tmp_path: Path) -> None:
    """5m -> 15m/30m/1h/1d aligns to 09:30 ET left-labeled bins and rejects downsampling."""
    n_5m = 78  # full RTH day 09:30..15:55
    opens = [100.0 + i * 0.1 for i in range(n_5m)]
    highs = [o + 0.5 for o in opens]
    lows = [o - 0.5 for o in opens]
    closes = [o + 0.2 for o in opens]
    volumes = [1_000.0] * n_5m
    df_5m = build_session_bars("2025-05-01", opens, highs, lows, closes, volumes)

    df_15m = resample_ohlcv(df_5m, "5m", "15m")
    assert len(df_15m) == 26
    first_15m = df_15m.iloc[0]
    assert float(first_15m["open"]) == pytest.approx(opens[0])
    assert float(first_15m["high"]) == pytest.approx(max(highs[:3]))
    assert float(first_15m["low"]) == pytest.approx(min(lows[:3]))
    assert float(first_15m["close"]) == pytest.approx(closes[2])
    assert float(first_15m["volume"]) == pytest.approx(3_000.0)

    df_30m = resample_ohlcv(df_5m, "5m", "30m")
    assert len(df_30m) == 13

    df_1h = resample_ohlcv(df_5m, "5m", "1h")
    # 09:30, 10:30, 11:30, 12:30, 13:30, 14:30, 15:30 stub = 7 bars
    assert len(df_1h) == 7
    et_times_1h = [
        cast(pd.Timestamp, ts).tz_convert(ET_TZ).strftime("%H:%M")
        for ts in pd.DatetimeIndex(df_1h.index)
    ]
    assert et_times_1h == ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    assert float(df_1h.iloc[-1]["volume"]) == pytest.approx(6_000.0)

    df_1d = resample_ohlcv(df_5m, "5m", "1d")
    assert len(df_1d) == 1
    assert float(df_1d.iloc[0]["volume"]) == pytest.approx(78_000.0)
    assert float(df_1d.iloc[0]["close"]) == pytest.approx(closes[-1])

    with pytest.raises(ValueError, match="Cannot downsample"):
        resample_ohlcv(df_15m, "15m", "5m")

    # Resampling via RthBarStore.load_universe
    RthBarStore(tmp_path, timeframe="5m").save_symbol("AAPL", df_5m)
    uni_15m = RthBarStore(tmp_path, timeframe="15m").load_universe(resample_from="5m")
    assert len(uni_15m["AAPL"]) == 26


def test_extended_hours_cross_midnight_1h_resampling_preserves_volume_and_dates() -> None:
    """Extended-hours 5m -> 1h across 23:00-00:55 ET never stamps day D into D-1 or drops bars."""
    day_d_minus_1 = build_session_bars(
        "2025-06-02",
        opens=[100.0 + i * 0.1 for i in range(12)],
        highs=[101.0 + i * 0.1 for i in range(12)],
        lows=[99.0 + i * 0.1 for i in range(12)],
        closes=[100.5 + i * 0.1 for i in range(12)],
        volumes=[100.0] * 12,
        start_hour=23,
        start_minute=0,
    )
    day_d = build_session_bars(
        "2025-06-03",
        opens=[102.0 + i * 0.1 for i in range(12)],
        highs=[103.0 + i * 0.1 for i in range(12)],
        lows=[101.0 + i * 0.1 for i in range(12)],
        closes=[102.5 + i * 0.1 for i in range(12)],
        volumes=[200.0] * 12,
        start_hour=0,
        start_minute=0,
    )
    raw_5m = pd.concat([day_d_minus_1, day_d]).sort_index()
    in_vol = float(raw_5m["volume"].to_numpy(dtype=float).sum())

    res_1h = resample_ohlcv(raw_5m, "5m", "1h", rth_only=False)
    out_vol = float(res_1h["volume"].to_numpy(dtype=float).sum())

    assert len(res_1h) == 2
    assert out_vol == pytest.approx(in_vol)
    et_idx = pd.DatetimeIndex(res_1h.index).tz_convert(ET_TZ)
    assert [ts.strftime("%Y-%m-%d %H:%M") for ts in et_idx] == [
        "2025-06-02 23:00",
        "2025-06-03 00:00",
    ]
    assert float(res_1h["volume"].iloc[0]) == pytest.approx(1_200.0)
    assert float(res_1h["volume"].iloc[1]) == pytest.approx(2_400.0)
    assert float(res_1h["open"].iloc[1]) == pytest.approx(102.0)

    # Single-day midnight-only input must never stamp backward into D-1.
    only_d_1h = resample_ohlcv(day_d, "5m", "1h", rth_only=False)
    assert len(only_d_1h) == 1
    only_d_et = pd.DatetimeIndex(only_d_1h.index).tz_convert(ET_TZ)
    assert [ts.strftime("%Y-%m-%d %H:%M") for ts in only_d_et] == ["2025-06-03 00:00"]
    assert float(only_d_1h["volume"].iloc[0]) == pytest.approx(2_400.0)


def test_signed_internal_symbols_preserve_negative_and_zero_bars(tmp_path: Path) -> None:
    """$TICK/$ADD/$VOLD/NYSE_TICK preserve <= 0 OHLC bars while equities still reject <= 0."""
    assert is_signed_internal_symbol("$TICK") is True
    assert is_signed_internal_symbol("$TICK_BC") is True
    assert is_signed_internal_symbol(" $tick_bc ") is True
    assert is_signed_internal_symbol(" $add ") is True
    assert is_signed_internal_symbol("$VOLD") is True
    assert is_signed_internal_symbol("nyse_tick") is True
    assert is_signed_internal_symbol("SPY") is False
    assert is_signed_internal_symbol("$VIX.X") is False
    assert is_signed_internal_symbol("$VIX_BC") is False

    ts0 = datetime(2025, 6, 2, 9, 30, tzinfo=ET_TZ).astimezone(UTC)
    ts1 = datetime(2025, 6, 2, 9, 35, tzinfo=ET_TZ).astimezone(UTC)
    ts2 = datetime(2025, 6, 2, 9, 40, tzinfo=ET_TZ).astimezone(UTC)
    ts3 = datetime(2025, 6, 2, 9, 45, tzinfo=ET_TZ).astimezone(UTC)
    ts4 = datetime(2025, 6, 2, 9, 50, tzinfo=ET_TZ).astimezone(UTC)

    raw = pd.DataFrame(
        {
            "open": [-1200.0, 0.0, -300.0, -100.0, 100.0],
            "high": [-400.0, 800.0, -50.0, float("inf"), 90.0],  # ts3 inf, ts4 inverted
            "low": [-1250.0, -200.0, -500.0, -200.0, 110.0],
            "close": [-600.0, 500.0, -100.0, -150.0, 95.0],
            "volume": [0.0, 0.0, 10.0, 0.0, 0.0],
        },
        index=pd.DatetimeIndex([ts0, ts1, ts2, ts3, ts4], name="timestamp"),
    )

    signed_df = clean_ohlcv_bars(raw, timeframe="5m", rth_only=True, allow_non_positive_prices=True)
    assert len(signed_df) == 3
    assert float(signed_df["open"].iloc[0]) == -1200.0
    assert float(signed_df["open"].iloc[1]) == 0.0

    # Equities still strictly reject <= 0 prices.
    eq_df = clean_ohlcv_bars(raw, timeframe="5m", rth_only=True, allow_non_positive_prices=False)
    assert eq_df.empty

    store = RthBarStore(tmp_path / "bars_5m", timeframe="5m", rth_only=True)
    store.save_symbol("$TICK", raw)
    reloaded = store.load_symbol("$TICK")
    assert len(reloaded) == 3
    assert float(reloaded["low"].iloc[0]) == -1250.0

    store.save_symbol("$TICK_BC", raw)
    reloaded_bc = store.load_symbol("$TICK_BC")
    assert len(reloaded_bc) == 3
    assert float(reloaded_bc["low"].iloc[0]) == -1250.0

    store.save_symbol("SPY", raw)
    assert store.load_symbol("SPY").empty

    # Resampling via load_universe preserves negative $TICK bars.
    store_1m = RthBarStore(tmp_path / "bars_1m", timeframe="1m", rth_only=True)
    bars_1m = pd.DataFrame(
        {
            "open": [-1200.0, -900.0, -800.0, -700.0, -600.0],
            "high": [-800.0, -700.0, -600.0, -500.0, -400.0],
            "low": [-1250.0, -1000.0, -900.0, -800.0, -700.0],
            "close": [-900.0, -800.0, -700.0, -600.0, -500.0],
            "volume": [0.0] * 5,
        },
        index=pd.DatetimeIndex(
            [datetime(2025, 6, 2, 9, 30 + i, tzinfo=ET_TZ).astimezone(UTC) for i in range(5)],
            name="timestamp",
        ),
    )
    store_1m.save_symbol("$TICK", bars_1m)
    uni_5m = RthBarStore(tmp_path / "bars_1m", timeframe="5m", rth_only=True).load_universe(
        ["$TICK"], resample_from="1m"
    )
    assert len(uni_5m["$TICK"]) == 1
    assert float(uni_5m["$TICK"]["open"].iloc[0]) == -1200.0
    assert float(uni_5m["$TICK"]["close"].iloc[0]) == -500.0


def test_hygiene_pyproject_manifest_gitignore_and_push_script_contracts() -> None:
    """Verify PEP 517 build metadata, root manifest parity, .gitignore, and push script guards."""
    repo_root = Path(__file__).resolve().parent.parent

    with (repo_root / "pyproject.toml").open("rb") as fh:
        pyproject = tomllib.load(fh)

    build_sys = pyproject["build-system"]
    assert build_sys["build-backend"] == "setuptools.build_meta"
    assert "setuptools" in "".join(build_sys["requires"])

    find_cfg = pyproject["tool"]["setuptools"]["packages"]["find"]
    assert find_cfg["namespaces"] is False
    assert find_cfg["include"] == ["rth_backtest*"]
    assert {"data*", "outputs*", "scripts*", "tests*", "tools*"}.issubset(set(find_cfg["exclude"]))

    py_modules = set(pyproject["tool"]["setuptools"]["py-modules"])
    pyright_include = set(pyproject["tool"]["basedpyright"]["include"])
    for root_py in sorted(repo_root.glob("*.py")):
        assert root_py.stem in py_modules, f"Missing {root_py.stem} in [tool.setuptools].py-modules"
        assert root_py.name in pyright_include, (
            f"Missing {root_py.name} in [tool.basedpyright].include"
        )

    gitignore_text = (repo_root / ".gitignore").read_text(encoding="utf-8")
    gitignore_lines = {line.strip() for line in gitignore_text.splitlines()}
    assert {"*.sqlite", "*.sqlite3", "*.db"}.issubset(gitignore_lines)
    assert "handoff.md" not in gitignore_text

    push_script = (repo_root / "push_to_github.ps1").read_text(encoding="utf-8")
    assert '"add", "-A"' not in push_script
    assert "add -A" not in push_script
    assert '"add", "-u"' in push_script
    assert r"handoff\.md" in push_script
    assert r"schwab_token\.json" in push_script
    assert r"\.(?:csv|png|html|sqlite|sqlite3|db)$" in push_script


def test_hygiene_push_to_github_env_example_and_pre_add_unstage_guards(tmp_path: Path) -> None:
    """Verify .env.example allowlist, pre-add IncludePaths rejection, and staged unstage cleanup."""
    repo_root = Path(__file__).resolve().parent.parent
    bare = tmp_path / "origin.git"
    work = tmp_path / "work"
    work.mkdir()

    def _git(*args: str, cwd: Path = work) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
        )

    assert _git("init", "--bare", str(bare), cwd=tmp_path).returncode == 0
    assert _git("init").returncode == 0
    assert _git("config", "user.email", "test@example.com").returncode == 0
    assert _git("config", "user.name", "Test").returncode == 0
    assert _git("config", "commit.gpgsign", "false").returncode == 0
    assert _git("remote", "add", "origin", str(bare)).returncode == 0

    shutil.copy2(repo_root / "push_to_github.ps1", work / "push_to_github.ps1")
    env_example = work / ".env.example"
    env_example.write_text("SAMPLE=1\n", encoding="utf-8")
    assert _git("add", "push_to_github.ps1", ".env.example").returncode == 0
    assert _git("commit", "-m", "init").returncode == 0
    assert _git("push", "-u", "origin", "HEAD").returncode == 0

    def _run_push(*extra_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(work / "push_to_github.ps1"),
                *extra_args,
            ],
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
        )

    # HYG-LOW-1: .env.example is allowed, while .env / .env.local / .env.example.bak are blocked.
    env_example.write_text("SAMPLE=2\n", encoding="utf-8")
    ok_res = _run_push("-Message", "update env example")
    assert ok_res.returncode == 0, ok_res.stdout + ok_res.stderr

    for bad_name in (".env", ".env.local", ".env.example.bak"):
        bad_file = work / bad_name
        bad_file.write_text("SECRET=1\n", encoding="utf-8")
        res = _run_push("-Message", f"block {bad_name}", "-IncludePaths", bad_name)
        combined = res.stdout + res.stderr
        assert res.returncode != 0, combined
        assert "Refusing to stage blocked IncludePath" in combined
        bad_file.unlink()

    # HYG-LOW-2 (pre-add guard): blocked IncludePath fails before `git add -u` stages anything.
    handoff = work / ".agents" / "brain" / "handoff.md"
    handoff.parent.mkdir(parents=True)
    handoff.write_text("private handoff\n", encoding="utf-8")
    env_example.write_text("SAMPLE=3\n", encoding="utf-8")
    pre_res = _run_push(
        "-Message", "bad include", "-IncludePaths", r".\.agents\brain\handoff.md"
    )
    pre_out = pre_res.stdout + pre_res.stderr
    assert pre_res.returncode != 0, pre_out
    assert "Refusing to stage blocked IncludePath" in pre_out
    assert _git("diff", "--cached", "--name-only").stdout.strip() == ""
    handoff.unlink()

    # HYG-LOW-2 (post-add unstage cleanup): force-staged blocked file is unstaged and rejected.
    leak = work / "outputs" / "leak.txt"
    leak.parent.mkdir(parents=True)
    leak.write_text("do not commit\n", encoding="utf-8")
    assert _git("add", "-f", "outputs/leak.txt").returncode == 0
    post_res = _run_push("-Message", "bad staged")
    post_out = post_res.stdout + post_res.stderr
    assert post_res.returncode != 0, post_out
    assert "Refusing to commit blocked staged path" in post_out
    staged_after = _git("diff", "--cached", "--name-only").stdout.splitlines()
    assert "outputs/leak.txt" not in staged_after


def test_barchart_downloader_redaction_warn_clean_float_and_optional_dep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify W9-LOW-01 optional dep, W9-B-02 input redaction, and W9-LOW-02 warn/_clean_float."""
    repo_root = Path(__file__).resolve().parent.parent
    with (repo_root / "pyproject.toml").open("rb") as fh:
        pyproject = tomllib.load(fh)
    assert pyproject["project"]["optional-dependencies"]["barchart"] == ["playwright"]

    # W9-B-02: direct disjunct isolation on _redact_debug_input_value (L13)
    redact = download_barchart_1m._redact_debug_input_value
    assert redact("password", "pw", "pw", None, "2026-01-01") == "<REDACTED>"
    assert redact("hidden", "field", "f1", "date", "2026-01-01") == "<REDACTED>"
    assert redact("text", "user_passwd", None, None, "2026-01-02") == "<REDACTED>"
    assert redact("text", "plain", "login_email", None, "2026-01-03") == "<REDACTED>"
    assert redact("text", "plain", "plain_id", "secret code", "2026-01-04") == "<REDACTED>"
    assert redact("text", "custom_field", None, None, "MyPlaintextSecret123!") == "<REDACTED>"
    assert redact("text", "empty_box", None, None, "   ") == ""
    assert redact("text", "start", None, None, " 01/02/2024 ") == "01/02/2024"
    assert redact("date", "from", None, None, "2024-01-02") == "2024-01-02"

    # W9-B-02: end-to-end _find_date_inputs debug dump redacts passwords/secrets in stdout
    class _FakeInputLocator:
        def __init__(
            self,
            *,
            input_type: str | None = "text",
            name: str | None = None,
            elem_id: str | None = None,
            placeholder: str | None = None,
            value: str = "",
        ) -> None:
            self._attrs: dict[str, str | None] = {
                "type": input_type,
                "name": name,
                "id": elem_id,
                "placeholder": placeholder,
            }
            self._value = value

        def get_attribute(self, attr: str) -> str | None:
            return self._attrs.get(attr)

        def input_value(self) -> str:
            return self._value

        def is_visible(self) -> bool:
            return True

    class _FakeCollection:
        def __init__(self, items: list[_FakeInputLocator]) -> None:
            self._items = items

        def count(self) -> int:
            return len(self._items)

        def nth(self, idx: int) -> _FakeInputLocator:
            return self._items[idx]

        @property
        def first(self) -> _FakeInputLocator:
            return self._items[0]

        def filter(self, **_kwargs: Any) -> _FakeCollection:
            return self

    class _FakePage:
        def __init__(self, visible_inputs: list[_FakeInputLocator]) -> None:
            self._visible_inputs = visible_inputs

        def locator(self, selector: str) -> _FakeCollection:
            if selector == "input:visible":
                return _FakeCollection(self._visible_inputs)
            return _FakeCollection([])

        def goto(self, _url: str, **_kwargs: Any) -> None:
            return None

        def wait_for_timeout(self, _ms: int) -> None:
            return None

    fake_inputs = [
        _FakeInputLocator(input_type="password", name="pw", value="2026-01-01"),
        _FakeInputLocator(input_type="text", name="user_passwd", value="2026-01-02"),
        _FakeInputLocator(input_type="text", elem_id="login_email", value="2026-01-03"),
        _FakeInputLocator(input_type="text", name="custom_field", value="MyPlaintextSecret123!"),
        _FakeInputLocator(input_type="text", name="empty_box", value="   "),
        _FakeInputLocator(input_type="text", name="start", value="01/02/2024"),
    ]
    fake_page = _FakePage(fake_inputs)
    with pytest.raises(RuntimeError, match="Unable to locate Start Date and End Date inputs"):
        download_barchart_1m._find_date_inputs(fake_page)

    debug_out = capsys.readouterr().out
    assert "2026-01-01" not in debug_out
    assert "2026-01-02" not in debug_out
    assert "2026-01-03" not in debug_out
    assert "MyPlaintextSecret123!" not in debug_out
    assert "value='<REDACTED>'" in debug_out
    assert "value=''" in debug_out
    assert "value='01/02/2024'" in debug_out

    # W9-LOW-02: _clean_float rejects non-finite strings and accepts formatted numbers
    for bad_num in ("nan", "NaN", "inf", "-inf", "Infinity"):
        with pytest.raises(ValueError, match="Non-finite numeric value"):
            download_barchart_1m._clean_float(bad_num)
    assert download_barchart_1m._clean_float("1,234.50") == "1234.5"

    # W9-LOW-02: _try_select_1m_intraday failure logs [WARN] exception type without raw message
    def _boom_select(_page: Any) -> None:
        raise RuntimeError("boom_secret_dom")

    def _stop_after_select(_page: Any) -> tuple[Any, Any]:
        raise RuntimeError("stop_after_select")

    monkeypatch.setattr(download_barchart_1m, "_try_select_1m_intraday", _boom_select)
    monkeypatch.setattr(download_barchart_1m, "_find_date_inputs", _stop_after_select)
    with pytest.raises(RuntimeError, match="stop_after_select"):
        download_barchart_1m._download_symbol_on_page(
            fake_page,
            "IWM",
            "https://example.invalid/iwm",
            date(2026, 6, 15),
            date(2026, 6, 19),
            45,
            tmp_path / "iwm_chunks",
            0.0,
            False,
            False,
        )
    warn_out = capsys.readouterr().out
    assert "[WARN] Auto-select 1m intraday dropdown failed for IWM: RuntimeError" in warn_out
    assert "boom_secret_dom" not in warn_out
