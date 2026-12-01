# Development workflow

For code changes, the primary agent coordinates this two-agent workflow:

1. Delegate implementation to `code_changer` with the concrete task and relevant constraints.
2. After implementation is complete, delegate a read-only review of the resulting diff to `code_checker`.
3. If the checker reports actionable findings, send those findings to `code_changer` for correction, then ask `code_checker` to review the updated diff. Repeat until the review has no actionable findings or a remaining issue is clearly documented.
4. The primary agent owns coordination, requested verification, and the final user-facing summary.

Keep the implementation scoped to the user's request. Preserve unrelated work in the checkout. Follow the user's verification instructions; do not add or run tests unless the user asks.
