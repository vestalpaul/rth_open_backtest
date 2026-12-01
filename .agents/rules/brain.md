---
trigger: always_on
description: Always-on lean brain rule, zero-lookahead gates, and writeback protocol for rth_open_backtest.
---

# RTH Open Backtest — Lean Brain Protocol

## Hot Memory (Auto-Inlined)
@[Active Context](../brain/activeContext.md)
@[Hard Constraints](../brain/constraints.md)

## On-Demand Context Reads
- Read `.agents/brain/testOracle.md` BEFORE modifying backtest, walk-forward, downloader, or test code.
- Read `.agents/brain/runtimeEnv.md` BEFORE running shell, `.venv`, or Schwab downloader commands.

## Confidence Bounding
- **<70% confidence:** STOP. Inspect more files or ask the user before editing.
- **70–90% confidence:** Proceed, explicitly flagging all assumptions in your response.
- **>90% confidence:** Freeze design and verify syntax, types, and edge cases only.

## Skill Delegation
- Invoke the global `quant-safety-auditor` skill BEFORE finalizing changes to signal features, intrabar fill logic, slippage/friction, position sizing, or walk-forward folds (do not duplicate its checklist here).

## Explicit Chat Confirmation Gate
- NEVER run `git commit`, `git push`, branch switches, or fresh Schwab browser OAuth flows without explicit `"yes"` confirmation in chat.

## End-of-Task Writeback
- Update `.agents/brain/activeContext.md` after completed work (keep a sliding window of `<= 10` entries and stay `<= 4,096` bytes).
- Record failure lessons in `.agents/brain/constraints.md` (`<= 4,096` bytes) using **Rule / Break Condition / Maintenance Tax**.
- Never create `myStory.md`, `decisionsMade.md`, or `.agents/workflows/` files.
