#!/usr/bin/env python3
"""E4.2: necessity and sufficiency of attribution-selected position sets (PDF Section 5).

    python src/necsuf.py --methods genetic greedy            # cheap
    python src/necsuf.py --methods gradient --n 30           # ~22 s per query per config
    python src/necsuf.py --report                            # tables and figure only

For each method, attribution (ism, deeplift, random control), k in {5, 10} and each
query input, counterfactuals are regenerated with a restricted editable set:

  necessity   of S: ONLY the positions in S may change (features_to_vary = S).
              Reported: % of inputs that still get a valid counterfactual.
  sufficiency of S: S is FROZEN, the rest of the 41 bp window may change
              (features_to_vary = window minus S). Reported, as the PDF defines it:
              % of inputs whose counterfactuals the freeze destroys (inputs that had a
              valid CF in E3 and have none now).

S = the top-k positions by |attribution| inside the window (same rule as overlap.py),
or k random window positions (fixed seed) for the control.
"Valid" = P(bound) >= 0.5 under the seed-1 model, the same rule as E3.

Each config is saved on its own in results/e4/ns_runs/ and skipped when it already
exists, so a long gradient run can be stopped and resumed, or split across terminals
with --attrs / --ks / --modes. Use --force to recompute.

Safety checks that fail loudly rather than quietly produce wrong numbers:
  * every counterfactual may only differ from the input at allowed positions;
  * the masked greedy reproduces results/e3/tier0/cfs_greedy.csv when the whole window
    is allowed;
  * DiCE exceptions are counted and printed, not hidden (see PDF Section 6: read the
    loss components before touching a hyperparameter).
Genetic DiCE is not seeded by generate_cfs, so its numbers vary slightly between runs.
"""
import argparse, os, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)   # dice_genetic noise
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from e4_common import (E3_DIR, E4_DIR, METHODS, ATTRS, WINDOW, SEED, load_queries, load_cfs,
                       load_pos_scores, topk_window)

KS = (5, 10)
MODES = ("necessity", "sufficiency")
ALL_ATTRS = ATTRS + ("random",)
LABEL = {"ism": "ISM", "deeplift": "DeepLIFT", "random": "random"}


# ------------------------------------------------------------------ position sets
def choose_S(attr, k, i, pos_scores):
    lo, hi = WINDOW
    if attr == "random":
        rng = np.random.default_rng([SEED, i, k])
        return np.sort(rng.choice(np.arange(lo, hi), size=k, replace=False))
    return np.sort(topk_window(pos_scores[attr][i], k))


def allowed_positions(S, mode):
    lo, hi = WINDOW
    if mode == "necessity":
        return [int(p) for p in S]
    return [p for p in range(lo, hi) if p not in set(int(s) for s in S)]


# ------------------------------------------------------------------ generators
def greedy_masked(cnn, seq, allowed, rank=0, threshold=0.5):
    """greedy_cf from src/counterfactuals.py with an arbitrary allowed-position list."""
    from data import onehot
    from model import predict_proba
    seq = np.array(seq, dtype=np.int8)
    edits, first = [], True
    p = float(predict_proba(cnn, onehot(seq[None]))[0])
    while p < threshold and len(edits) < len(allowed):
        cands, meta = [], []
        for pos in allowed:
            for b in range(4):
                if b == seq[pos]:
                    continue
                alt = seq.copy(); alt[pos] = b
                cands.append(alt); meta.append((pos, b))
        scores = predict_proba(cnn, onehot(np.stack(cands)))
        order = np.argsort(-scores)
        best = int(order[min(rank, len(order) - 1)] if first else order[0])
        first = False
        if scores[best] <= p:
            break
        pos, new = meta[best]
        seq[pos], p = new, float(scores[best])
        edits.append(pos)
    return seq, edits


def gen_greedy(cnn, seq, allowed, k=4):
    out = []
    for r in range(k):
        s, e = greedy_masked(cnn, seq, allowed, rank=r)
        if e:
            out.append(s)
    return np.stack(out) if out else np.empty((0, 101), np.int8)


def gen_dice(exp, method, query_df_row, allowed, k=4, max_iter=None):
    from counterfactuals import frame_to_seqs, COLS, OUTCOME
    kw = dict(total_CFs=k, desired_class=1, features_to_vary=[COLS[p] for p in allowed])
    if method == "genetic":
        kw["proximity_weight"] = 0.0            # PDF Section 4
        if max_iter:
            kw["maxiterations"] = max_iter      # DiCE genetic default is 500 generations
    if method == "gradient" and max_iter:
        kw["max_iter"] = max_iter               # DiCE gradient default is 5000 iterations
    res = exp.generate_counterfactuals(query_df_row.drop(columns=[OUTCOME], errors="ignore"), **kw)
    got = res.cf_examples_list[0].final_cfs_df
    if got is None or not len(got):
        return np.empty((0, 101), np.int8)
    return frame_to_seqs(got)


def selftest_greedy(cnn, seqs, e3_dir, n=5):
    """Masked greedy with the full window must equal what E3 wrote."""
    ref = load_cfs("greedy", e3_dir)
    lo, hi = WINDOW
    from counterfactuals import BASES
    for i in range(min(n, len(seqs))):
        got = gen_greedy(cnn, seqs[i], list(range(lo, hi)))
        want = ref[ref.input_id == i].sort_values("cf_id").sequence.tolist()
        got = ["".join(BASES[b] for b in s) for s in got]
        assert got == want, f"masked greedy differs from cfs_greedy.csv on input {i}"
    print(f"selftest ok: masked greedy reproduces cfs_greedy.csv on {min(n, len(seqs))} inputs")


# ------------------------------------------------------------------ per-query time limit
# DiCE has no wall-clock limit. When the editable set is too small to flip an input,
# DiCE genetic can search for hours (observed: input 15, top-5 ISM, necessity). The only
# reliable way to bound that is to run DiCE in a child process and kill it on timeout.
def _dice_worker(conn, method, model_path, data_path, e3_dir):
    """Child process: build the explainer once, then answer (input, allowed, max_iter) requests."""
    import warnings as _w
    import pandas as _pd
    _w.filterwarnings("ignore", category=_pd.errors.PerformanceWarning)
    from data import load_splits
    from model import load_model
    from counterfactuals import build_data, check_encoding, make_explainer, seqs_to_frame
    cnn = load_model(model_path)
    (Xtr, ytr), _, _ = load_splits(0, data_path)
    d, df = build_data(Xtr, ytr)
    check_encoding(d, df)
    exp = make_explainer(cnn, d, df, method)
    qdf = seqs_to_frame(load_queries(e3_dir)[1])
    conn.send(("ready", None))
    while True:
        msg = conn.recv()
        if msg is None:
            break
        i, allowed, max_iter = msg
        try:
            conn.send(("ok", gen_dice(exp, method, qdf.iloc[[i]], allowed, max_iter=max_iter)))
        except Exception as e:
            conn.send(("err", f"{type(e).__name__}: {e}"[:200]))


class TimedDice:
    """DiCE in a child process with a per-query timeout. A timed-out query is recorded as
    'did not flip within the budget' (error column starts with TimeoutError)."""

    def __init__(self, method, args, worker=_dice_worker, start_timeout=900):
        import multiprocessing as mp
        self.ctx, self.worker, self.start_timeout = mp.get_context("spawn"), worker, start_timeout
        self.cfg = (method, args.model, args.data, args.e3)
        self.proc = self.conn = None
        self._start()

    def _start(self):
        self.conn, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=self.worker, args=(child,) + self.cfg, daemon=True)
        self.proc.start()
        if not self.conn.poll(self.start_timeout):
            raise RuntimeError("DiCE worker did not start")
        kind, val = self.conn.recv()
        if kind != "ready":
            raise RuntimeError(f"DiCE worker failed to start: {val}")

    def run(self, i, allowed, timeout, max_iter=None):
        self.conn.send((i, allowed, max_iter))
        if self.conn.poll(timeout):
            kind, val = self.conn.recv()
            if kind == "ok":
                return val
            raise RuntimeError(val)
        self.proc.terminate()
        self.proc.join()
        self._start()                       # fresh worker for the next query
        raise TimeoutError(f"no counterfactual within {timeout}s")

    def close(self):
        try:
            self.conn.send(None)
            self.proc.join(timeout=10)
        except Exception:
            pass
        if self.proc.is_alive():
            self.proc.terminate()


# ------------------------------------------------------------------ run
def run(args):
    from data import load_splits, onehot
    from model import load_model, predict_proba
    q, qseqs = load_queries(args.e3)
    n = min(args.n or len(qseqs), len(qseqs))
    pos = load_pos_scores(args.e4)
    cnn = load_model(args.model)
    os.makedirs(f"{args.e4}/ns_runs", exist_ok=True)

    selftest_greedy(cnn, qseqs, args.e3)
    if args.probe:
        from counterfactuals import attach_loss_probe
        attach_loss_probe()

    for method in args.methods:
        base = load_cfs(method, args.e3)
        base_valid = set(base[base.p_seed1 >= 0.5].input_id.astype(int))
        exp = qdf = runner = None
        if method != "greedy" and args.timeout:
            runner = TimedDice(method, args)
        elif method != "greedy":
            from counterfactuals import build_data, check_encoding, make_explainer, seqs_to_frame
            (Xtr, ytr), _, _ = load_splits(0, args.data)
            d, df = build_data(Xtr, ytr)
            check_encoding(d, df)
            exp = make_explainer(cnn, d, df, method)
            qdf = seqs_to_frame(qseqs)

        def solve(i, attr, k, mode):
            """One input under one configuration -> (row, error kind) ; kind in '', 'timeout', 'error'."""
            S = choose_S(attr, k, i, pos)
            allowed = allowed_positions(S, mode)
            err, kind = "", ""
            try:
                if method == "greedy":
                    cfs = gen_greedy(cnn, qseqs[i], allowed)
                elif runner is not None:
                    cfs = runner.run(i, allowed, args.timeout, args.max_iter)
                else:
                    cfs = gen_dice(exp, method, qdf.iloc[[i]], allowed, max_iter=args.max_iter)
            except Exception as e:                   # counted and reported, never silent
                cfs, err = np.empty((0, 101), np.int8), f"{type(e).__name__}: {e}"[:200]
                kind = "timeout" if isinstance(e, TimeoutError) else "error"
            if len(cfs):
                changed = set(np.flatnonzero((cfs != qseqs[i][None]).any(0)).tolist())
                bad = changed - set(allowed)
                if bad:
                    raise RuntimeError(f"{method}/{attr}/k{k}/{mode} input {i}: edited "
                                       f"positions {sorted(bad)} outside the allowed set")
                valid = predict_proba(cnn, onehot(cfs)) >= 0.5
            else:
                valid = np.zeros(0, bool)
            row = dict(method=method, attribution=attr, k=k, mode=mode, input_id=i,
                       n_allowed=len(allowed), n_cfs=len(cfs), n_valid=int(valid.sum()),
                       baseline_valid=i in base_valid, error=err)
            return row, kind

        for mode in args.modes:
            for attr in args.attrs:
                for k in args.ks:
                    fn = f"{args.e4}/ns_runs/{method}_{attr}_k{k}_{mode}.csv"
                    t0, n_err, n_to, first_err = time.time(), 0, 0, ""

                    if args.retry_timeouts:
                        # Re-run ONLY the inputs that hit the time limit, with the (larger)
                        # --timeout given now, and update the file in place. Finished inputs
                        # are untouched. Use the same --timeout for every attribution so the
                        # comparison stays fair.
                        if not os.path.exists(fn):
                            print(f"skip (no file to retry): {fn}")
                            continue
                        old = pd.read_csv(fn)
                        hit = old[old.error.fillna("").str.startswith("TimeoutError")].input_id.astype(int).tolist()
                        if args.ids:
                            hit = [i for i in hit if i in set(args.ids)]
                        if not hit:
                            print(f"nothing to retry: {fn}")
                            continue
                        if "rerun_timeout" not in old:
                            old["rerun_timeout"] = np.nan
                        old["error"] = old["error"].astype(object)
                        for i in hit:
                            row, kind = solve(i, attr, k, mode)
                            j = old.index[old.input_id == i][0]
                            for key, val in row.items():
                                old.at[j, key] = val
                            old.at[j, "rerun_timeout"] = args.timeout
                            n_to += kind == "timeout"
                            n_err += kind == "error"
                            first_err = first_err or (row["error"] if kind == "error" else "")
                            print(f"  retry {method}/{attr}/k{k}/{mode} input {i}: valid CFs "
                                  f"{row['n_valid']}/{row['n_cfs']} {row['error'][:40]} ({time.time() - t0:.0f}s)",
                                  flush=True)
                            old.to_csv(fn, index=False)      # save after every retry: safe to interrupt
                        print(f"updated {fn}  ({len(hit)} retried, {n_to} timed out again, {n_err} DiCE errors)")
                        continue

                    if os.path.exists(fn) and not args.force:
                        print(f"skip (exists): {fn}")
                        continue
                    rows = []
                    for i in range(n):
                        row, kind = solve(i, attr, k, mode)
                        n_to += kind == "timeout"
                        if kind == "error":
                            n_err += 1
                            first_err = first_err or row["error"]
                        rows.append(row)
                        print(f"  {method}/{attr}/k{k}/{mode}: {i + 1}/{n}  "
                              f"valid CFs {row['n_valid']}/{row['n_cfs']}  ({time.time() - t0:.0f}s)",
                              flush=True)
                    pd.DataFrame(rows).to_csv(fn, index=False)
                    msg = f"saved {fn}  ({time.time() - t0:.0f}s, {n_err} DiCE errors, {n_to} timeouts)"
                    if n_err:
                        msg += f"\n  first error: {first_err}"
                    if n_err == n:
                        msg += ("\n  !! EVERY query raised: this is a setup problem, not a result. "
                                "Run counterfactuals.py --smoke --probe before trusting anything.")
                    print(msg)
        if runner is not None:
            runner.close()


# ------------------------------------------------------------------ report
def wilson(x, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def report(args):
    """Two versions of every percentage:

    *_pct       after retries: a retried input counts as solved if the retry found a CF.
    *_base_pct  at the BASE time limit: an input that was ever retried hit the base limit
                (only TimeoutError rows are retried), so it counts as unsolved. This one is
                comparable across attributions even if only some of them were retried.

    Figure: necessity (top row) uses the base-limit percentages, because retries were not
    applied equally to every attribution; sufficiency (bottom row) uses the after-retry
    percentages, because counting every retried input as "destroyed" would invent an effect.
    --final-budget draws both rows after retries.
    """
    files = sorted(f for f in os.listdir(f"{args.e4}/ns_runs") if f.endswith(".csv"))
    if not files:
        raise SystemExit("no runs in results/e4/ns_runs yet")
    runs = pd.concat([pd.read_csv(f"{args.e4}/ns_runs/{f}") for f in files], ignore_index=True)
    if "rerun_timeout" not in runs:
        runs["rerun_timeout"] = np.nan
    runs["retried"] = runs["rerun_timeout"].notna()
    runs = runs[runs.baseline_valid]            # only inputs that had a valid CF in E3
    out = []
    for (m, a, k), g in runs.groupby(["method", "attribution", "k"], sort=False):
        row = dict(method=m, attribution=a, k=k)
        for mode, key in (("necessity", "necessity_pct"), ("sufficiency", "sufficiency_pct")):
            h = g[g["mode"] == mode]
            if not len(h):
                continue
            solved = h.n_valid >= 1
            variants = {key: solved if mode == "necessity" else ~solved,
                        key.replace("_pct", "_base_pct"):
                            (solved & ~h.retried) if mode == "necessity" else (~solved | h.retried)}
            for kk, hit in variants.items():
                x = int(hit.sum())
                lo, hi = wilson(x, len(h))
                row.update({kk: 100 * x / len(h), kk + "_lo": 100 * lo, kk + "_hi": 100 * hi})
            row.update({f"n_{mode}": len(h), f"timeouts_{mode}": int(h.error.fillna("").str.startswith("Timeout").sum()),
                        f"retried_{mode}": int(h.retried.sum())})
        out.append(row)
    summ = pd.DataFrame(out)
    summ.to_csv(f"{args.e4}/necsuf_summary.csv", index=False, float_format="%.2f")
    show = [c for c in summ.columns if not c.endswith(("_lo", "_hi"))]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summ[show].round(1).to_string(index=False))

    fig, axes = plt.subplots(2, len(KS), figsize=(9, 6), sharey="row")
    methods = [m for m in METHODS if m in set(summ.method)]
    x = np.arange(len(methods))
    for r, (stem, title) in enumerate((("necessity", "Necessity: only S may change,\n% inputs still flipped"),
                                       ("sufficiency", "Sufficiency: S frozen,\n% inputs whose CF is destroyed"))):
        key = stem + ("_pct" if (args.final_budget or stem == "sufficiency") else "_base_pct")
        for c, k in enumerate(KS):
            ax = axes[r, c]
            for j, a in enumerate(ALL_ATTRS):
                s = summ[(summ.attribution == a) & (summ.k == k)].set_index("method").reindex(methods)
                if key not in s or s[key].isna().all():
                    continue
                err = np.vstack([s[key] - s[key + "_lo"], s[key + "_hi"] - s[key]])
                xs = x + (j - 1) * 0.26
                ax.bar(xs, s[key], 0.25, yerr=err, capsize=2, label=LABEL[a],
                       color=f"C{j}", hatch="//" if a == "random" else None)
                # value label above the error bar, so a 0% bar still shows a visible "0"
                for xi, v, hi in zip(xs, s[key], s[key + "_hi"]):
                    if not np.isnan(v):
                        ax.text(xi, hi + (1.5 if r == 0 else 0.6), f"{v:.0f}",
                                ha="center", va="bottom", fontsize=6)
            ax.set_xticks(x); ax.set_xticklabels(methods)
            ax.set_title(f"{title}  (top-{k})", fontsize=9)
            suf_top = np.nanmax(summ["sufficiency_pct_hi"].values)
            ax.set_ylim(0, 110 if r == 0 else max(30, 5 * np.ceil((suf_top + 6) / 5)))
    axes[0, 0].set_ylabel("%"); axes[1, 0].set_ylabel("% (own scale)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    budget = ("after retries" if args.final_budget else
              "necessity: base limit (same for every attribution); sufficiency: after retries")
    fig.suptitle(f"time budget: {budget}   |   error bars: 95% Wilson interval", fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(f"{args.e4}/necsuf.png", dpi=200)
    print(f"wrote {args.e4}/necsuf_summary.csv, necsuf.png ({budget})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--attrs", nargs="+", default=list(ALL_ATTRS), choices=ALL_ATTRS)
    ap.add_argument("--ks", nargs="+", type=int, default=list(KS))
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--n", type=int, default=None, help="first n of the E3 queries (default all 50)")
    ap.add_argument("--model", default="models/tier0_seed1.pt")
    ap.add_argument("--data", default="data/tier0.npz")
    ap.add_argument("--e3", default=E3_DIR)
    ap.add_argument("--e4", default=E4_DIR)
    ap.add_argument("--probe", action="store_true", help="print DiCE loss per iteration (gradient)")
    ap.add_argument("--max-iter", type=int, default=None,
                    help="cap DiCE iterations: gradient (default 5000) or genetic generations (default 500). If you lower "
                         "it, say so in the report: it can turn slow-converging queries into misses")
    ap.add_argument("--timeout", type=float, default=None,
                    help="seconds allowed per DiCE query (genetic/gradient); a query that exceeds it is "
                         "killed and recorded as 'no counterfactual within the budget'. Declare it in the report.")
    ap.add_argument("--retry-timeouts", action="store_true",
                    help="re-run only the inputs whose saved result is a TimeoutError, using the "
                         "--timeout given now (use a larger one); updates the CSVs in place")
    ap.add_argument("--ids", nargs="+", type=int, default=None,
                    help="with --retry-timeouts: only these input ids")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true", help="only aggregate saved runs")
    ap.add_argument("--final-budget", action="store_true",
                    help="plot the after-retry percentages instead of the base-limit ones")
    args = ap.parse_args()
    if not args.report:
        run(args)
    report(args)


if __name__ == "__main__":
    main()