"""
Beginner-friendly SENSEX wrapper script.

Like the other index wrappers, this file only holds SENSEX's own settings; the
download itself is shared in `index_1m_5y_data_fetch_dhan_common.py`.

Default SENSEX values used here:
- security_id = 51 (the index row Dhan lists under BSE)
- exchange segment = IDX_I (Dhan's segment for every index, NSE and BSE alike)
- instrument type = INDEX
- output CSV = backtest_outputs/sensex_5y_1min_data.csv

Run:  python algo.py fetch-data --index sensex
"""

import os

from index_1m_5y_data_fetch_dhan_common import IndexFetchDefaults, run_index_fetcher

# Anchor the output to the repository, so the file lands in the same place no matter
# which folder the script is started from.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SENSEX_DEFAULTS = IndexFetchDefaults(
    display_name="SENSEX",
    security_id="51",
    default_output=os.path.join(_REPO_ROOT, "backtest_outputs", "sensex_5y_1min_data.csv"),
)


if __name__ == "__main__":
    run_index_fetcher(SENSEX_DEFAULTS)
