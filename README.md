# stem_separator

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

A short description of the project.

## Web app

Log in, upload a song, pick a model (Demucs, Open-Unmix or Spleeter), and listen to the stems in a
synchronized mixer with mute, solo and volume per stem. You can download each stem as a WAV or all
of them as a ZIP. Each user sees only their own songs and stems.

Spleeter runs in its own TensorFlow environment (`backends/spleeter`), so the worker needs `uv`.
That environment is installed on the first Spleeter job (`make aws_deploy` does it up front).

Architecture (all on AWS):

- **Amazon Cognito** stores users and shows the login page. The API swaps the login code for
  tokens and keeps them in HttpOnly cookies.
- **DynamoDB** keeps job status, keyed by user and job, so a user can only read their own jobs.
- **SQS** queues jobs; a separate `stemsep worker` process takes them one at a time.
- **S3** holds songs and stems under `users/<user-id>/`. The bucket is private, and the browser
  downloads stems through short-lived signed URLs that the API gives only to the owner.

The API always runs on your laptop at http://localhost:8000 (Cognito allows plain-HTTP logins
only for localhost). There are two environments with separate resources and users:

```bash
make requirements frontend_install   # Python and npm dependencies
make frontend_build                  # build the React app into frontend/dist
aws login                            # AWS session (region from ~/.aws/config)
```

**Dev**: everything runs on your laptop, no EC2.

```bash
make aws_dev_setup     # dev bucket, queue, table and user pool -> .env.aws.dev (once)
make dev_serve         # API and frontend on http://localhost:8000
make dev_worker        # in a second terminal: separations on your laptop
```

**Production**: the worker runs on an EC2 instance, the API on your laptop.

```bash
make aws_setup         # bucket, queue, table, user pool, IAM, EC2 instance -> .env.aws (once)
make aws_deploy        # copy the code to the instance and (re)start the worker
make aws_serve         # API and frontend on http://localhost:8000
make aws_stop          # stop the instance when you're done; `make aws_start` to resume
```

The login page is hosted by Cognito and styled by `scripts/login_style.py`. After changing the
app's colors or logo, run `make dev_login_style` (or `make aws_login_style`) to update it.

New users sign up on the login page and confirm their email with a code. Use `localhost`, not
`127.0.0.1`, in the browser: the login only returns to the address registered in Cognito.
For frontend development, run `make dev_serve` and `make frontend_dev` side by side, then open
http://localhost:5173 (after logging in, you land on port 8000; go back to 5173).
If there's no GPU quota, use `INSTANCE_TYPE=m7i.xlarge make aws_setup` (CPU only, slower).
If your IP changes, rerun `make aws_setup` to allow SSH from the new one.

REST API (FastAPI, interactive docs at `/docs`). Everything except `/api/auth/*` requires login
and only shows the logged-in user's jobs:

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/auth/login`, `/api/auth/logout` | Log in or out through Cognito |
| GET | `/api/me` | Logged-in user's email |
| GET | `/api/models` | Available models and their stems |
| GET | `/api/info` | Upload limit, default model, accepted file types |
| GET | `/api/jobs` | Your jobs, newest first |
| POST | `/api/jobs` | Upload a song (`file`, `model` as multipart form) |
| GET | `/api/jobs/{id}` | Job status and progress |
| PATCH | `/api/jobs/{id}` | Rename a finished job's song (JSON `{"name": "..."}`, extension is kept) |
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

