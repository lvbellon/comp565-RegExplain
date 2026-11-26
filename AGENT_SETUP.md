# Agent setup instructions: COMP 565 RegExplain

These instructions are for an AI coding agent (or a teammate) setting up this
repository on a new machine. Follow the steps in order and report the result of
the final check. Project context, roles and conventions live in
`COMP 565 RegExplain Team Handoff.md`; read it before writing any code.

## 1. Repositories

| Remote | URL | Use |
| --- | --- | --- |
| `origin` | https://github.com/lvbellon/comp565-RegExplain | The team repo. Push here. |
| `upstream` | https://github.com/yueliyl/RegExplain | The instructor's starter code. **Never push here.** Pull only. |

```bash
git clone https://github.com/lvbellon/comp565-RegExplain
cd comp565-RegExplain
git remote add upstream https://github.com/yueliyl/RegExplain
```

To get instructor updates later: `git pull upstream main`.

## 2. Python environment

Python 3.12 is used. Create the virtual environment **outside the repo and
outside OneDrive** (or any synced folder).

**Why:** on Windows, torch installs files whose full path exceeds the 260
character limit when the venv sits under a long OneDrive path, and pip fails
with `OSError: [Errno 2] No such file or directory ... epilogue_thread_apply_logsumexp.h`.
OneDrive syncing also corrupts venvs (a previous one lost `pyvenv.cfg` and
`python.exe`).

Windows (PowerShell):

```powershell
python -m venv C:\venvs\regexplain
C:\venvs\regexplain\Scripts\python.exe -m pip install --upgrade pip
C:\venvs\regexplain\Scripts\python.exe -m pip install -r requirements.txt
C:\venvs\regexplain\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv ~/venvs/regexplain
source ~/venvs/regexplain/bin/activate
pip install -r requirements.txt
```

The torch install takes several minutes; run it in the background if your
tool has a timeout.

**Do not upgrade or change pinned versions** in `requirements.txt`. dice-ml in
particular must stay at 0.12 (its behaviour changes across releases). Expected
versions: torch 2.14.1, captum 0.9.0, dice-ml 0.12, memelite 0.5.0,
numpy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0, matplotlib 3.10.9,
logomaker 0.8.7, scipy 1.17.1.

## 3. Final check

```bash
python tier1_loader.py tier1_CTCF_K562.npz
```

Expected output (split sizes must match exactly):

```
train  n= 29388  positives= 14694  length=101
val    n=  3174  positives=  1587  length=101
test   n=  7438  positives=  3719  length=101
```

If these numbers differ, stop and report; do not re-split the data.

## 4. Rules for working in this repo

- **Branches:** one per person: `data-models` (Person 1), `xai` (Person 2),
  `cai` (Person 3). Merge to `main` through small pull requests; never push
  broken code to `main`.
- **Do not commit** the venv, `data/` (generated Tier 0 data) or `models/`
  (weights). `.gitignore` already excludes them.
- **Seeds:** simulation seed 0; Tier 0 models seed 1 (main) and seed 2;
  Tier 1 model seed 1. Record every seed in the README.
- **Encoding:** A, C, G, T = 0, 1, 2, 3. One-hot shape (N, 4, 101). Keep L = 101.
- **File layout and handoff formats:** follow the tables in the handoff
  document (`src/model.py` with `load_model(path)`, `data/tier0.npz`,
  `results/e1/` … `results/ext/`).
- **Terms:** use the PDF's words ("counterfactual", "attribution",
  "editable window", "motif creation rate").
- Read the PDF (`COMP565_Fall2026_Course_Project_RegExplain.pdf`),
  especially Section 6 (DiCE on DNA) and Section 12 (Pitfalls), before
  implementing anything.
