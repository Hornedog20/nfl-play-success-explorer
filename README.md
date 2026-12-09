# NFL Play Success Explorer

STAT 6387E capstone, Fall 2026 — Jason Horne.

The app compares the fitted current-situation logistic regression, current-situation MLP with team strength, and the selected one-play GRU with team strength. The objective is positive EPA on eligible offensive run/pass plays. It is a research demonstration, not a play-call recommendation tool.

## Run locally

First run the export helper in the trained project notebook to generate `model_bundle.json`. The exporter verifies probability parity against the existing test predictions. Then install the two dependencies and launch:

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy

Upload `app.py`, `inference.py`, `requirements.txt`, `model_bundle.json`, and this README to the root of a public GitHub repository. Deploy `app.py` via Streamlit Community Cloud. The full play-by-play data and training environment are not needed for serving the app.

## Data and methods

Source: https://github.com/nflverse/nflverse-data/releases/tag/pbp . Training: 2018–2023 regular seasons; validation: 2024; test: 2025. The app uses exact exported weights, scaler parameters, and category ordering from the notebook. The GRU gate calculation is reproduced in NumPy and checked against the original PyTorch predictions before export. Two retrospective examples are selected for large probability differences and are not representative. No current-play outcomes are exported. Prior team EPA uses only completed earlier games in the season. No model training takes place in the app. Regulation-only UI; the original evaluation also includes overtime plays where eligible.
