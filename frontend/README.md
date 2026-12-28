# Dashboard page

The React source of the page the runner serves on `http://127.0.0.1:8787/` when `DASHBOARD_ENABLED=true`. What the page shows is described in [the dashboard's design document](../docs/lld/monitoring_dashboard.md); why it is built this way is in [ADR-0027](../docs/adr/0027_react_frontend_with_a_committed_build.md).

**You do not need any of this to run the bot.** The finished page is committed in `dependencies/dashboard_assets/`.

## Setup (once)

The page needs Node.js 22.12 or newer to build. If you do not have it, this puts a private copy in a git-ignored folder, from the repository root:
```
.venv\Scripts\nodeenv --node=lts .node_env
.node_env\Scripts\Activate.ps1
```
Run the second line in every new terminal. Then, in `frontend/`:
```
npm ci
```

## Change the page

1. Edit the files in `src/`.
2. Check and rebuild:
   ```
   npm run lint
   npm test
   npm run build
   ```
3. Commit your change **together with** `dependencies/dashboard_assets/`. CI rebuilds the page and fails if they differ.
4. Restart the runner to see it: the page is read into memory at startup.

`npm run test:watch` reruns the tests as you type.

To see changes at once while the runner is up, use `npm run dev` and open the address it prints. It asks the runner on port 8787 for its data. The live/paper button does not work there, because the runner accepts that request only from its own page.

## Folders

| Folder | What it holds |
|---|---|
| `src/shared/` | How numbers are written, browser storage, styles |
| `src/live/` | The live page: polling, tables, the live/paper toggle |
| `src/live/chart/` | The chart. `chart_controller.js` drives the chart library; the other `.js` files are plain calculations |
| `tests/` | One test file per source file or page, in the same folders |
| `tests/fixtures/` | TA-Lib reference values, written by `tests/dependencies/test_dashboard_indicator_fixture.py` in the repository root |

Three rules worth knowing before you change something:
- A value nobody could work out is shown as a dash, never as 0.
- Only `src/live/live_toggle_api.js` may send anything to the runner. A test enforces it.
- File names are `snake_case`, as everywhere in this repository.
