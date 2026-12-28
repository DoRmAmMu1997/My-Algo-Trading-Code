# ADR-0027: The dashboard page is a React app with a committed build

**Status:** Accepted
**Date:** 2026-12-28
**Deciders:** repository owner

## Context

The dashboard page had grown to 2,189 lines of hand-written JavaScript in one file. It
built its tables by joining HTML strings, so every name had to be escaped by hand, and a
control that was missing from the HTML blanked the whole page.

Its tests were Python tests that read that file as text, or cut functions out of it and ran
them under Node.js. They skipped wherever Node was missing, which included the operator's
own PC.

The operator asked for the page to move to React, with tests written the way React projects
write them. A second page, the strategy sandbox ([0028](0028_strategy_sandbox_as_a_separate_program.md)),
stands on the same foundation.

One fact limits every option: the page is served by the **live-money runner**, which has no
JavaScript tooling and should not need any.

## Decision

### 1. The source is in `frontend/`, and the finished page is committed

Vite builds the source in `frontend/` into `frontend/dist/`: one HTML, one CSS and one
JavaScript file per page, plus the licences of the packages inside. Those files are in git. The runner
reads them at startup exactly as before, so **running the bot never needs Node.js**.

Each page is a build of its own and shares no file with the other. A change to the sandbox
therefore cannot alter what the live-money runner serves, and a reviewer sees that at once:
`dashboard.js` is simply not in the change.

The finished pages were first kept in `dependencies/dashboard_assets/`, beside the server that
hands them out. They moved at the operator's request: `dependencies/` is for the scripts the
programs import, and everything a browser loads is in `frontend/`. They need a folder of their own
there, because source and result share the names `index.html` and `sandbox.html`. A test keeps page
files out of every other folder.

The file names carry no content hash, because `dashboard_server.py` serves a frozen list of
files.

### 2. CI proves that the committed page is the one the source builds

The `frontend` job installs the locked packages, audits them, lints, tests, builds, and then
fails if `frontend/dist/` changed. Without that, a reviewed source change
could be merged while the runner kept serving the old page.

### 3. Nothing about the safety contract changes

Same routes, same security headers, same loopback bind, and GET only apart from the opt-in
toggle ([0016](0016_read_only_loopback_monitoring_dashboard.md),
[0021](0021_dashboard_live_mode_toggle.md)). The one write lives in one small file,
`live_toggle_api.js`. `tests/dependencies/test_frontend_policy.py` checks that on the
source, and checks on the built file that the page knows no address but the runner's own.

### 4. The chart stays outside React

React is good at tables that change a little. The chart holds up to half a million candles
and a zoom the operator set by hand. So `chart_controller.js` owns the chart library, and
React only tells it what to show. The arithmetic (CPR bands, joining history, drawings,
indicators) is in small modules with no page and no chart in them.

### 5. Tests are Vitest and React Testing Library, in `frontend/tests/`

They mirror `frontend/src/`. This is the one exception to
[ADR-0010](0010_tests_in_a_mirrored_tests_tree.md): Node looks for packages in the folders
above a file, so tests outside `frontend/` could not import the testing library.

The indicator check against TA-Lib is split in two so that neither half can skip. A Python
test keeps a committed file of TA-Lib values correct, and a Vitest test compares the page's
indicators with that file.

### 6. The move and the new look are separate changes

The page first moved to React looking exactly as before, so it could be compared with the old one
picture by picture. Its design was reworked afterwards, together with the sandbox page, on the same
styles. What was decided there and why is in
[the dashboard's design document](../lld/monitoring_dashboard.md#how-it-looks-and-why). Two limits
came from this ADR: no font may be downloaded, and the page still sends nothing but the toggle.

## Options considered

| Option | Verdict |
|---|---|
| **Build with Vite, commit the result** | **Chosen.** Normal React tooling and tests, and nothing new on the trading machine. Cost: a generated file in git, kept honest by CI. |
| Build when the runner starts | Rejected. A trading morning would depend on Node, npm and a build that can fail. |
| React from a CDN, or without a build step | Rejected. A page beside live positions must not load code from the internet, and React 19 no longer ships a ready-made browser file. |
| Serve the page from a separate Node server | Rejected. A second long-running process to watch, for no gain. |

## Consequences

- **Editing `frontend/dist/` by hand is always wrong.** The next build
  overwrites it, and CI refuses it.
- **`frontend/` has fixed line endings** in `.gitattributes`. They end up in the built page, so a
  Windows checkout would otherwise build a different one than CI.
- **A package update needs a person.** Dependabot's pull request fails CI until somebody
  rebuilds the page and looks at it.
- **The vendored chart library is gone.** The same version, 5.2.1, now comes from npm, with
  its attribution logo and footer credit kept.
- **The old and new pages were compared before the switch**, on one simulated session built
  from real candles: text, layout and chart pixels, across timeframes, both instruments and
  every CPR group. Three faults of the old page were found and not carried over:
  - on the Daily chart, the current minute was drawn as an extra candle beside today's;
  - after switching to BANKNIFTY, the S/R menu still listed NIFTY's levels;
  - a reply for one index that arrived after a switch could move the other index's last candle.
