# EPL 499 — Challenge A workspace

Challenge A distinguishes **fully human-written text (0)** from **human-written,
AI-polished text (1)**. This repository contains the local workspace setup and
input validation. The team writes the graded models, features, experiments,
interpretation, and report.

| Path | Purpose |
| --- | --- |
| `data/A/{train,test}.csv` | Local copies of the supplied course data, ignored by Git |
| `local-materials/assignment.pdf` | Local copy of the assignment, ignored by Git |
| `tools/check_data.py` | Infrastructure check: validates the supplied CSV files |
| `tests/test_check_data.py` | Tests for the input check using synthetic examples |
| [docs/challenge-a-scope.md](docs/challenge-a-scope.md) | Scope, required comparisons, interface and handoff |
| `requirements.txt` | Verified versions for the initial scikit-learn environment |

## Setup and run

From the project root on Windows, with Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools/check_data.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS/Linux use `python3.13 -m venv .venv` and `.venv/bin/python` in place
of the Windows interpreter path. The input check and its tests use only the
Python standard library; starting model dependencies are listed separately
so teammates can add the tools their own implementation needs.

On a new checkout, extract `data/A/train.csv` and `data/A/test.csv` from the
official `datasets.zip`. The checker verifies the specified row counts,
labels, column names, nonempty fields, unique IDs and absence of exact text
overlap across the provided splits. It prints counts, never text or sample IDs.
It does not assess semantic near-duplicates.

The official `test.csv` is labeled validation for comparison; representations
and classifiers must be fitted on `train.csv` only. This workspace does not
implement Challenges B or C and is not the final team submission.
