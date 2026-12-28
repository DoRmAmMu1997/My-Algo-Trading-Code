# ADR-0025: Every folder and file is snake_case

**Status:** Accepted
**Date:** 2026-12-22
**Deciders:** repository owner
**Supersedes:** the "keep spaced folder names" part of
[ADR-0014](0014_tiered_rename_of_spaced_filenames.md)

## Context

ADR-0014 renamed the spaced **files** and kept the spaced **folders**. That left
several styles side by side: `Signal Generators/`, `My Backtest Files (For
Reference)/`, `Dependencies/`, `trading_runtime/`, `docs/lld/market-data.md`,
`Readme.md` next to `README.md`. Every command needed quotes, every new file raised
the question of which style to follow, and a path was easy to mistype.

ADR-0014 rejected the folder rename for one reason: it assumed the broker adapters'
bare-name imports (`from broker_contract import ...`) would have to become dotted
imports, which would change behaviour on the live-order path. That is not so. Those
imports depend on which folder is on `sys.path`, not on what the folder is called.

## Decision

Every folder and file is `snake_case`: lowercase letters, digits and underscores.

| Before | After |
|---|---|
| `Signal Generators/` | `signal_generators/` |
| `My Backtest Files (For Reference)/` | `backtest_files/` |
| `Data Extractors/` | `data_extractors/` |
| `Backtest Outputs/` (not tracked) | `backtest_outputs/` |
| `Dependencies/`, `Tests/` | `dependencies/`, `tests/` |
| `Kotak API/`, `CPR Strategy/`, ... | `kotak_api/`, `cpr_strategy/`, ... |
| `docs/lld/market-data.md`, `requirements-ai.txt`, ... | `docs/lld/market_data.md`, `requirements_ai.txt`, ... |

**Exceptions** are names we do not choose: `README.md`, `CLAUDE.md`, `AGENTS.md`,
`LICENSE`, `.pre-commit-config.yaml`, the vendored `NorenApi.py`, and everything in
`dependencies/dashboard_assets/vendor/` (since replaced by `package-lock.json`, see
[ADR-0027](0027_react_frontend_with_a_committed_build.md)).
`tests/dependencies/test_repository_policy.py` holds that list and fails on any other
name.

**Labels are not paths.** `CPR Strategy`, `Regime Adaptive Strategy`, `CPR AI Agent
Strategy` and the other Google Sheet row names keep their spaces. They must match the
operator's Sheet, and a changed label would silently drop that strategy's P&L row.

**No logic changes.** `load_module()` and the bare-name imports stay exactly as they
were. The strategy folders are still not packages, so a plain import would load a
second copy of a module that must exist only once.

## Consequences

**Easier:** no quoting, one rule to remember, and a test that applies it.

**Harder / accepted:**

- **An existing checkout needs one manual step.** Git renames only what it tracks, so
  `.env`, the BTST overnight book, the journals and the price data stay in the old
  folders. On Windows the folder also keeps its old capitals, and Python then cannot
  find `dependencies`. `python scripts/migrate_folder_names.py` fixes both, and
  `algo.py` refuses to start until it has run.
- Branches started before this change need a rebase.
- Older commit messages, pull requests and
  [ADR-0009](0009_importlib_loading_for_spaced_filenames.md) / ADR-0014 still use the
  old names. Those two are left as history.
- Files that are generated at run time and never committed keep their names, such as
  Dhan's `all_instrument <date>.csv`.

**To revisit when:** no checkout still has the old folders. The migration script, the
check in `algo.py` and the old names in `.gitignore` can then be deleted.
