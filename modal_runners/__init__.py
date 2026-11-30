"""Ephemeral Modal runners for the four hackathon papers (arXiv 2605.01417,
2602.00950, 2603.14326, 2509.23355).

Safety model (hard guardrails):
- ZERO accidental GPU spend. Every runner defaults to plan-only dry-run mode and
  refuses to touch Modal unless `--confirm-gpu` is passed explicitly.
- Hard $15 Modal credit floor (see common.MODAL_CREDIT_FLOOR_USD): when the env var
  MODAL_REMAINING_CREDITS_USD is set, a run whose estimated cost would take the
  balance below the floor is refused even with `--confirm-gpu`.
- Ephemeral apps only: the runners build modal.App objects for one-shot
  `modal run`-style execution; nothing here is ever served persistently.

Nothing here has been executed on a GPU (30 Nov 2026).
"""

__all__ = ["common"]
