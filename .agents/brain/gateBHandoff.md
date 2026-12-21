# Gate B Audit Handoff — ThetaData `L-6` & `L-7` Remediation

- **Gate B Mode:** `Mode B: Fast Micro-Audit` (Protected Critical-Path File: `download_thetadata_chains.py`)
- **Prior IDs Remediated:** `L-6`, `L-7` (from `.agents/brain/handoff.md`)
- **Gate A Stamp (Python 3.14.9, `.venv`):**
  - `.py` files scanned: `33` | Inline suppressions (`noqa`/`type: ignore`/`pyright: ignore`): `0`
  - `ruff check --no-cache .`: **0 errors** (`exit 0`)
  - `basedpyright`: **0 errors, 0 warnings, 0 notes** (`exit 0`)
  - `pytest -v`: **88/88 PASSED** (`exit 0`, 3 upstream deprecation warnings)

## Modified Ranges
- `download_thetadata_chains.py:12` — Added `import re`.
- `download_thetadata_chains.py:331-358` — Updated `_is_non_retryable_message()` to match `({NAME}):` prefixes; added `_format_exception_error()` preserving non-retryable MRO base and gRPC `code()` token `[<TOKEN>]`.
- `download_thetadata_chains.py:405-443` — Added `_percent_encoded_pattern()` (case-insensitive `%XX` hex classes, exact-case `re.escape` literals, zero quantifiers/backtracking); updated `_redact_secret()` for raw + deduplicated `quote()` / `quote_plus()` variants.
- `download_thetadata_chains.py:769` — `_download_single_expiration()` formats errors via `_redact_secret(_format_exception_error(exc), api_key)` (3-tuple return unchanged).
- `download_thetadata_chains.py:1285` — `_execute_symbol_jobs()` formats errors via `_redact_secret(_format_exception_error(exc), api_key)` (`_run_process_job()` 4-tuple unchanged).
- `tests/test_options_core.py:2370-2467` — Added `test_thetadata_l6_l7_defense_in_depth`.

## Key Audit Focus
- Verify `_percent_encoded_pattern()` has no catastrophic backtracking, keeps non-encoded literals exact-case, and does not over-redact different-case text.
- Verify `_redact_secret()` covers raw, uppercase/lowercase/mixed-case percent-encoded `quote()`, and `quote_plus()` (`+` spaces) without altering secret-free output.
- Verify `_format_exception_error()` + `_is_non_retryable_message()` fast-fail non-retryable subclasses (`ThetaAuthError(AuthenticationError)`) and gRPC `code()` tokens (`[PERMISSION_DENIED]`) with `attempts == 1`, while keeping transient `RuntimeError` retryable.
- Verify return tuple signatures of `_download_single_expiration()` (3-tuple) and `_run_process_job()` (4-tuple) remain unchanged.
