# Contributing to leakage-audit

Thanks for your interest in leakage-audit. Bug reports, documentation fixes, and small focused improvements are welcome.

## Development setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/ahmadi-hossein/leakage-audit.git
cd leakage-audit
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install pytest
```

On Windows, activate the virtual environment with `.venv\Scripts\activate` instead of the `source` command.

## Running the tests

```bash
python -m pytest
```

The suite in `tests/test_audit.py` builds small synthetic images with planted exact and near duplicates. It checks dataset loading, exact-duplicate detection, cluster formation, that a cluster-aware split has zero leakage, and that the acquisition-bias probe runs.

## Trying a change on demo data

```bash
python examples/make_demo_data.py demo_data
leakage-audit audit demo_data
```

The demo generator plants duplicates, so it is a quick way to see the audit output without using a real dataset.

## Before opening a pull request

- Keep the change small and focused on one problem.
- Add or update a test when behaviour changes.
- Run the full test suite and make sure it passes.
- Describe the problem and the fix clearly. For changes to the audit, split, or probe logic, include before and after numbers on demo or synthetic data.
- Do not commit private datasets or generated audit outputs.
- Update the README or CHANGELOG when user-visible behaviour changes.

## Reporting a problem

Open an issue with the command you ran, your Python version, the dataset layout (one subfolder per class, with image counts), what you expected, and what happened instead. A small synthetic example that reproduces the problem helps most. Please do not upload private images.
