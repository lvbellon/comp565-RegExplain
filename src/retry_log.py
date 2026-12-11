#!/usr/bin/env python3
"""Record of the retries that were applied, read back from the saved results.

    python src/retry_log.py            # prints and writes results/e4/retry_log.txt

--retry-timeouts only re-runs inputs whose saved result is a TimeoutError, and marks every
row it touched with the limit used (column rerun_timeout). So the ids and limits of all
retries are in results/e4/ns_runs/*.csv; this script prints them as commands.

The ids are those that timed out IN OUR RUN. DiCE genetic is unseeded and timeouts depend
on machine speed, so a fresh run can time out on different inputs; to repeat the idea on a
fresh run, run --retry-timeouts without --ids (it picks the timed-out inputs itself).
"""
import glob, os, sys
import pandas as pd


def main(e4="results/e4"):
    lines = []
    for f in sorted(glob.glob(f"{e4}/ns_runs/*.csv")):
        d = pd.read_csv(f)
        if "rerun_timeout" not in d or d["rerun_timeout"].isna().all():
            continue
        m, mode, k, a = d.method.iloc[0], d["mode"].iloc[0], int(d.k.iloc[0]), d.attribution.iloc[0]
        still = d.error.fillna("").astype(str).str.startswith("Timeout").sum()
        for lim, g in d[d["rerun_timeout"].notna()].groupby("rerun_timeout"):
            ids = sorted(g.input_id.astype(int).tolist())
            lines.append(f"python src/necsuf.py --methods {m} --modes {mode} --ks {k} --attrs {a} "
                         f"--retry-timeouts --timeout {int(lim)} --ids {' '.join(map(str, ids))}"
                         f"   # {len(ids)} retried, {int(g.n_valid.eq(0).sum())} still without CF; "
                         f"{still} TimeoutError rows remain in this file")
    out = "\n".join(lines) if lines else "no retries recorded"
    print(out)
    with open(f"{e4}/retry_log.txt", "w") as fh:
        fh.write(out + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
