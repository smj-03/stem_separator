# stem_separator

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

A short description of the project.

## Web app

Upload a song in the browser, pick a model (Demucs or Open-Unmix), and listen to the stems in a
synchronized mixer with mute, solo and volume per stem. You can download each stem as a WAV or all
of them as a ZIP. Jobs run one at a time in the background and are kept in `data/web/` between restarts.

```bash
make requirements frontend_install   # Python and npm dependencies
make frontend_build                  # build the React app into frontend/dist
make serve                           # API + frontend on http://127.0.0.1:8000
```

For frontend development, run `make serve` and `make frontend_dev` side by side, then open
http://localhost:5173. Vite reloads on changes and proxies `/api` to port 8000.
`stemsep serve --help` lists the server options (device, data directory, upload limit).

REST API (FastAPI, interactive docs at `/docs`):

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/models` | Available models and their stems |
| GET | `/api/info` | Compute device, upload limit, default model |
| GET | `/api/jobs` | All jobs, newest first |
| POST | `/api/jobs` | Upload a song (`file`, `model` as multipart form) |
| GET | `/api/jobs/{id}` | Job status and progress |
| DELETE | `/api/jobs/{id}` | Delete a job and its files (not while running) |
| GET | `/api/jobs/{id}/stems/{stem}` | Stem as 32-bit float WAV (`?download=true` to save) |
| GET | `/api/jobs/{id}/stems.zip` | All stems in one ZIP |

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         stemsep and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── stemsep   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes stemsep a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------

