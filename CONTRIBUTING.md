# Contributing

Thanks for helping improve Vision-Based Smart Parking.

## Development setup

Use Python 3.10–3.12 and create an isolated virtual environment.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-experiments.txt
python -m pip install pytest
```

## Run checks

```bash
python -m pytest -q
python -m compileall -q .
```

The automated test suite covers shared image preprocessing, HOG feature shape, filename metadata parsing, and group-resolution behavior. It does not require the PKLot dataset or trained checkpoint.

## Experiment and data rules

- Never commit raw datasets, private camera footage, credentials, virtual environments, or generated caches.
- Document dataset source, license/permission, preprocessing, split strategy, seeds, and hardware.
- Keep all tuning inside training/validation data. Do not tune against an external test set.
- Report date/site grouping and sample counts alongside metrics.
- Do not describe crop classification as full-scene detection or offline inference as live monitoring.
- Include a small reproducible test or experiment when changing preprocessing, grouping, training, or inference behavior.

## Pull requests

1. Explain the research or engineering question.
2. Describe the files and behavior changed.
3. Include test results and any metric changes.
4. State limitations and known failure cases.
