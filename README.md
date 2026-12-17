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

## Running on AWS

In cloud mode the API puts songs into S3 and job ids into an SQS queue. A separate
`stemsep worker` process takes jobs from the queue, separates them and uploads the stems (and a
ZIP) back to S3. The browser downloads stems from S3 through short-lived signed URLs. The API and
the worker run as systemd services on one EC2 GPU instance, which only your IP can reach, and the
app asks for a password.

```bash
aws login              # session for your AWS account (region from ~/.aws/config)
make aws_setup         # S3 bucket, SQS queue, IAM role, SSH key, g4dn.xlarge instance -> .env.aws
make aws_deploy        # build the frontend, copy the code, start the services, print the URL
make aws_stop          # stop the instance when you're done (it costs about $0.5 per hour)
make aws_start && make aws_deploy   # later: start it again (the IP changes)
```

To demo from your laptop, run `make aws_serve`: the API runs on http://127.0.0.1:8000 but uses
the same S3 bucket and SQS queue, and the worker on EC2 does the separations.

For development there's a separate environment with its own bucket and queue, where the API
and the worker both run on your laptop (no EC2, no password):

```bash
make aws_dev_setup     # stemsep-dev-* bucket and queue -> .env.aws.dev
make dev_serve         # API on http://127.0.0.1:8000
make dev_worker        # in a second terminal: separations on your laptop (MPS)
```

The password is `STEMSEP_PASSWORD` in `.env.aws`; any username works. If your IP changes, add it
to the `stemsep` security group (or rerun `make aws_setup`). If there's no GPU quota, use
`INSTANCE_TYPE=c7i.2xlarge make aws_setup` (CPU only, slower).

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

