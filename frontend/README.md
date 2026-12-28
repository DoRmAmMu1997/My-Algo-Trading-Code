# The two pages

The React source of both pages:

| Page | Address | Served by | Design |
|---|---|---|---|
| Live dashboard | `http://127.0.0.1:8787/` | the runner, when `DASHBOARD_ENABLED=true` | [monitoring dashboard](../docs/lld/monitoring_dashboard.md) |
| Strategy sandbox | `http://127.0.0.1:8788/` | `python algo.py sandbox` | [strategy sandbox](../docs/lld/strategy_sandbox.md) |

Why it is built this way is in [ADR-0027](../docs/adr/0027_react_frontend_with_a_committed_build.md).

**You do not need any of this to run the bot or the sandbox.** The finished pages are committed in `dist/`.

## Setup (once)

Building needs Node.js 22.12 or newer. If you do not have it, this puts a private copy in a git-ignored folder, from the repository root:
```
.venv\Scripts\nodeenv --node=lts .node_env
.node_env\Scripts\Activate.ps1
```
Run the second line in every new terminal. Then, in `frontend/`:
```
npm ci
```

## Change a page

1. Edit the files in `src/`.
2. Check and rebuild:
   ```
   npm run lint
   npm test
   npm run build
   ```
3. Commit your change **together with** `dist/`. CI rebuilds the pages and fails if they differ.
4. Restart the runner or the sandbox to see it: each reads its page into memory at startup.

`npm run test:watch` reruns the tests as you type.

To see changes at once, use `npm run dev` and open the address it prints, with `/sandbox.html` at the end for the sandbox. The data comes from the running programs on ports 8787 and 8788. The live/paper button does not work there, because the runner accepts that request only from its own page.

The two pages are built separately, so a change in `src/sandbox/` cannot alter the live page.

## Folders

| Folder | What it holds |
|---|---|
| `src/shared/` | Styles and chart colours, how numbers are written, browser storage, and the few parts both pages use |
| `src/live/` | The live page: polling, tables, the live/paper toggle |
| `src/live/chart/` | The chart. `chart_controller.js` drives the chart library; the other `.js` files are plain calculations |
| `src/sandbox/` | The sandbox page. `builder/` is the left side, `results/` the right side |
| `dist/` | The finished pages, written by `npm run build`. The runner and the sandbox serve these, so they are committed. Never edit them: the next build overwrites them |
| `tests/` | One test file per source file or page, in the same folders |
| `tests/fixtures/` | TA-Lib reference values and real sandbox answers, written by `tests/dependencies/test_dashboard_indicator_fixture.py` and `tests/strategy_sandbox/test_sandbox_page_answers.py` in the repository root |

Four rules worth knowing before you change something:
- Each colour has one job: green and red for money, amber for something to check, blue for something to press. The rest of the look is explained at the top of `src/shared/dashboard.css`.
- A value nobody could work out is shown as a dash, never as 0.
- Only `src/live/live_toggle_api.js` may send anything to the runner. A test enforces it.
- File names are `snake_case`, as everywhere in this repository.
