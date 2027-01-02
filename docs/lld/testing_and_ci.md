# LLD — Test architecture, coverage budgets, and CI

**Owns:** `tests/` · `.github/workflows/quality_and_security.yml` ·
`scripts/check_coverage_thresholds.py` · the `[tool.*]` sections of `pyproject.toml` ·
`.pre-commit-config.yaml`
**Related ADRs:** [0009](../adr/0009_importlib_loading_for_spaced_filenames.md), [0010](../adr/0010_tests_in_a_mirrored_tests_tree.md), [0025](../adr/0025_snake_case_for_every_path.md)

---

## 1. Layout

**Every Python test lives under `tests/`, mirroring the source tree.** Runtime folders
contain only runtime code. The React pages are the one exception: their tests are in
`frontend/tests/`, mirroring `frontend/src/`
([ADR-0027](../adr/0027_react_frontend_with_a_committed_build.md)).

```
tests/
├── test_nifty_multi_strategy_master.py        the façade (`nifty_multi_strategy_master.py`)
├── test_market_data_health.py                 feed validation and freshness
├── trading_runtime/                           the runner, one or more files per module
│   ├── runtime_test_support.py                loads the ONE shared copy of the runner (not a test)
│   ├── test_runtime_config*.py · test_runtime_market_data.py · test_runtime_live_safety.py
│   ├── test_trading_runtime_package.py        import rules between the runner's modules
│   ├── runner/                                live gates, session state, dashboard, reporting, shutdown
│   └── workers/                               every strategy worker
├── dependencies/                              conftest.py; broker contract, sizing, redaction, dashboard,
│   │                                            overnight book, repository policy, …
│   └── dhan_api/ · flattrade_api/ · zerodha_api/ · mstock_api/     one adapter suite each
├── signal_generators/                         one folder or file per strategy family
├── backtest_files/                            conftest.py; the shared replay harnesses and option pricing
├── strategy_sandbox/                          the sandbox engine and server; sandbox_support.py holds the shared candles
└── data_extractors/                           candle and option downloads, resume, expiry calendar
```

The exact file and test counts change with almost every pull request, so they are not
repeated here. `git ls-files tests` lists the files; every run below prints its own count.

### 1.1 Two rules when adding a test

1. **Put it at the mirrored path.** A test for `dependencies/foo.py` goes to
   `tests/dependencies/test_foo.py`.
2. **Give it a repository-unique filename.** There are no `__init__.py` files, so
   pytest's `prepend` import mode keys modules by *basename*. Two files named
   `test_utils.py` anywhere in the tree would collide.

### 1.2 The conftests

Six folders carry a `conftest.py`. Each one puts the **source** folder on
`sys.path` — never the test folder:

| Conftest | Inserts |
|---|---|
| `tests/dependencies/` | `dependencies/` |
| `tests/backtest_files/` | `backtest_files/` |
| `tests/signal_generators/btst_option_buying/` | `signal_generators/btst_option_buying/` |
| `tests/signal_generators/cpr_ai_agent/` | `signal_generators/cpr_ai_agent/` |
| `tests/signal_generators/sl_hunting_ai_agent/` | `signal_generators/sl_hunting_ai_agent/` |
| `tests/signal_generators/regime_adaptive_strategy/` | that folder **and** `signal_generators/` |

They exist because those source folders are not packages and their
modules import each other by bare name (`import sl_hunting_tools`,
`from check_env_config import audit`). Pointing at the source folder means the
tests exercise **the same import resolution production uses**.

Each conftest inserts **only what it needs**. A repository-wide `sys.path` entry
would let a test resolve an import production never performs, hiding a missing
dependency or an accidental cross-strategy coupling — which is exactly what the
CPR AI conftest's comment warns about.

The Regime Adaptive one adds the parent too, because `regime_common` re-exports
shared indicators from `misc_strategy_common` one level up.

---

## 2. Running the suites

```bash
python -m pytest tests/test_nifty_multi_strategy_master.py tests/trading_runtime -q
```

```bash
python -m unittest tests.test_market_data_health
```

```bash
python -m pytest "tests/signal_generators" "tests/dependencies" "tests/data_extractors" "tests/backtest_files" "tests/strategy_sandbox" -q
```

```bash
cd frontend && npm test
```

The commands are independent and can run side by side. Keep the first in a process of its
own: its files share one loaded copy of the runner, with `dhanhq` mocked and `dependencies/.env` kept out.
A single file also runs alone, for example
`python -m pytest tests/trading_runtime/workers/test_runtime_worker_atm.py -q`.

---

## 3. What covers the runner

The runner is type-checked in a mypy call of its own (`python -m mypy
nifty_multi_strategy_master.py`), which follows the façade's imports into
`trading_runtime/`. The strategy sandbox has its own call too
(`python -m mypy strategy_sandbox`). Type checking says nothing about trading behaviour, so the
runner is also covered by:

- `compileall` — syntax and consistency,
- `tests/test_nifty_multi_strategy_master.py` and `tests/trading_runtime/` — they
  load it once via `importlib`, with `dhanhq` mocked.

---

## 4. Coverage budgets

Branch coverage is enabled globally (`[tool.coverage.run] branch = true`,
`concurrency = ["thread"]` because safety paths execute in worker threads,
`relative_files = true` so the JSON report is identical on Windows and Linux).

Coverage.py has exactly **one** global `fail_under`, so the stricter per-module
budgets are enforced from `coverage.json` by
`scripts/check_coverage_thresholds.py`:

| Tier | Floor | Modules |
|---|---|---|
| Repository floor | **79%** | everything (CI measured **79.8%** on `main` at `2f5594a`; PR #303 raised it from 77%; 77% came from 76% in PR #266; 76% came from 75% in PR #244; 75% came from 74% in PR #230; 74% came from 73% in PR #195; PR #181 had made CI run the SL Hunting worker tests; original MAT-110 baseline was 54.7%) |
| Safety / data-safety | **90%** | `broker_contract`, `execution_ledger`, `startup_exposure`, `trading_lifecycle`, `market_data_health`, `tick_bar_builder`, `next_open_entry`, `risk_sizing`, `order_splitting`, `secret_redaction`, `swing_book` |
| Broker adapters | **80%** | Kotak, Shoonya, Flattrade, Dhan, Zerodha, mStock |

Two deliberate properties of the checker:

- **A module missing from the coverage report is a FAILURE**, not a pass.
  Otherwise renaming or deleting a file would silently retire its budget.
- **Every live adapter must have a `BROKER_THRESHOLDS` row.** A broker added
  without one escapes the 80% policy — which is exactly what happened when the
  Dhan adapter first landed. Adding the row is part of adding a broker.

`omit` excludes `tests/`, the reference backtests, and the vendored `NorenApi.py`.

---

## 5. CI

`.github/workflows/quality_and_security.yml`, on every push and pull request,
across **Python 3.12, 3.13 and 3.14** (3.14 is the operator's local runtime; 3.12
catches newer-only syntax). `permissions: contents: read` — the workflow only reads.

**Job `verify`:**

| Step | Purpose |
|---|---|
| install core + dev + ai + codex-ai, `pip check` | one resolvable environment |
| `pip_audit --local` | audits the clean resolved tree, not a developer's system Python (temporarily skips only CVE-2026-137940, until Pillow 13.1.0 is released) |
| `pre_commit validate-config` | the hook config itself is valid |
| branch-enabled coverage over all three suites + threshold script | the budgets above |
| `compileall` | the syntax gate for every file, including those outside mypy |
| `ruff check .` | lint |
| `mypy` | scoped in `pyproject.toml` to identifier-named modules |
| `bandit -r .` | security; B101/B105/B110 skipped, vendored + reference code excluded |

**Job `frontend`:** installs the locked npm packages, audits them, lints, runs the
Vitest suite and builds the dashboard and sandbox pages. It then fails if
`frontend/dist/` changed, because the programs serve the committed
build. It is the only job that needs Node.js.

**Job `broker-dependencies`:** installs `requirements_brokers.txt` in its own
clean environment and re-runs the broker contract and Flattrade adapter suites.
It is separate because Kotak's official SDK (`kotakneoapi`) declares `pandas<3`,
which conflicts with the audited core set (pandas 3.x) — asking
pip to build that combined graph is impossible, so the upstream environment is
validated in isolation instead. Every Kotak test runs on fakes except one, which
imports the adapter against the installed SDK and checks that the SDK accepts
every argument the adapter passes and that its own logging stays switched off.

CI never runs the authenticated CPR AI smoke command, and never opens a real
socket — **a green build proves nothing about the websocket transport**, which is
why enabling it live requires clean paper sessions
([ADR-0005](../adr/0005_rest_vs_websocket_market_data.md)).

---

## 6. Policy tests

`tests/dependencies/test_repository_policy.py` tests the *repository*, not the
runtime. It asserts, without contacting any network:

- dependency sets are exact (`==` pins) and Kotak uses its official Git tag;
- CI runs the audit, branch coverage, and every dependency set;
- Dependabot updates pip, npm and GitHub Actions weekly;
- CI tests the frontend and compares the committed pages with a fresh build;
- coverage config stays branch-enabled at the 79% floor;
- every `cpr_ai_*.py` module is inside mypy's scope;
- `env.example` documents every `_env_*` key the code reads (>300 found, as a
  sanity check that the AST walk still works);
- `CLAUDE.md` and `AGENTS.md` share one identical runtime section;
- architecture docs make both optional agents visible and carry no stale
  worker-roster claims;
- every committed ADR and LLD is linked from `docs/README.md`, and the index
  links nothing that does not exist;
- every relative link inside `docs/` resolves.

The last three are the **documentation staleness gate**, and they answer three
different ways docs rot:

| Failure | Caught by |
|---|---|
| A doc describes a roster or agent set the code no longer has | `test_current_architecture_docs_distinguish_core_from_optional_agents` — covers `README.md`, `signal_generators/README.md`, `AGENTS.md`, `CLAUDE.md`, the master file, **and `docs/hld/system_overview.md`** |
| A new ADR/LLD lands unlinked, or the index points at a deleted file | `test_every_committed_design_document_is_linked_from_the_docs_index` (checked in both directions) |
| A rename breaks a cross-reference between documents | `test_relative_links_inside_the_committed_docs_resolve` |

`docs/superpowers/` is excluded from all three: it is gitignored session working
material, not product documentation ([ADR-0011](../adr/0011_committed_docs_untracked_superpowers.md)).

Each of these was verified to **fail** on a deliberate mutation before being
committed — an unlinked ADR, a dangling index link, a renamed cross-reference,
and an agent dropped from the HLD. A policy test that cannot fail is worse than
no test, because it reads like coverage.

---

## 7. Local gates

```bash
pip install -r requirements.txt
```

Then the same commands CI runs (§2 and §5). `.pre-commit-config.yaml` wires
check-only hooks — ruff, merge-conflict, YAML, large-file, debug-statement.
**Policy: hooks check, never rewrite**, so a commit never changes content the
author did not review. Install once with `pre-commit install`.

---

## 8. Testing conventions

- **No network, ever.** Broker HTTP, browser flows, Telegram, Google Sheets and
  both LLM SDKs are mocked or injected. `test_broker_contract.py` spawns
  short-lived subprocesses to verify `sys.path` semantics, which is the one place
  a subprocess is legitimate.
- **Optional dependencies skip, not fail.** Broker/SDK-specific cases skip when
  the dependency is absent.
- **Fixtures are small and literal.** Safety tests assert on specific candles and
  quantities rather than generated data, so a failure names the case.
- **Add the test before the change** for anything in the safety tier.
