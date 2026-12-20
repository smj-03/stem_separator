# stem_separator

Music source separation toolkit supporting Demucs, MDX-Net (KUIELab), Open-Unmix, and Spleeter via both a CLI
(`stemsep separate`) and an AWS-backed FastAPI + React web app with a synchronized Web Audio mixer.

## Web app

Log in, upload a song, pick a model (Demucs, MDX-Net, Open-Unmix or Spleeter), and listen to the stems in a
synchronized mixer with mute, solo and volume per stem. You can download each stem as a WAV or all
of them as a ZIP. Each user sees only their own songs and stems.

Spleeter runs in its own TensorFlow environment (`workers/spleeter`), so the worker needs `uv`.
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
├── Makefile                     <- Common dev, test, lint, build, and AWS tasks
├── pyproject.toml               <- Python package metadata, dependencies, ruff & pytest config
├── stemsep                      <- Python package
│   ├── cli.py                   <- Typer CLI (`separate`, `serve`, `worker`, `evaluate`, `report`)
│   ├── worker.py                <- SQS background worker executing separations
│   ├── evaluation               <- MUSDB18-HQ benchmark pipeline (BSS Eval v4, SI-SDR, resources, reports)
│   │   ├── metrics.py           <- museval (SDR/SIR/SAR/ISR), SI-SDR, 4-stem & 2-stem target mapping
│   │   ├── resources.py         <- Wall-clock, peak RAM (incl. child processes), and CUDA VRAM monitor
│   │   ├── runner.py            <- Resumable MUSDB18-HQ evaluation runner and SiSEC18 aggregation
│   │   └── report.py            <- Comparison CSV/Markdown tables and 300 DPI PNG charts
│   ├── separation               <- Separation backends behind `BaseSeparator`
│   │   ├── base.py              <- Common interface and `SeparationResult`
│   │   ├── audio.py             <- Shared ffmpeg audio decoder
│   │   ├── device.py            <- Default PyTorch device selection
│   │   ├── demucs.py            <- Demucs adapter
│   │   ├── mdx.py               <- KUIELab MDX-Net adapter (ONNX Runtime)
│   │   ├── openunmix.py         <- Open-Unmix adapter (with chunked overlap-add)
│   │   └── spleeter.py          <- Subprocess adapter for the Spleeter worker
│   └── api                      <- Web backend (FastAPI + AWS)
│       ├── app.py               <- REST API routes, auth middleware, static frontend mount
│       ├── auth.py              <- Cognito OAuth 2.0 + HttpOnly cookie session handling
│       ├── catalog.py           <- Allowed web models and metadata
│       ├── cloud.py             <- DynamoDB + S3 `JobStore` and `CloudJobManager`
│       └── jobs.py              <- Job schemas, filename sanitization, ZIP packaging
├── workers
│   └── spleeter                 <- Isolated TensorFlow 2.13 environment & worker script
├── frontend                     <- React + TypeScript + Vite SPA and Web Audio mixer
│   └── src
│       ├── api.ts               <- Typed REST client
│       ├── hooks.ts             <- Job polling and hash routing hooks
│       ├── audio                <- `MixerEngine` (Web Audio) and Cache Storage layer
│       └── components           <- Upload form, history list, job view, mixer, waveform
├── scripts                      <- AWS provisioning (`aws_setup.sh`), deploy (`aws_deploy.sh`),
│                                   and Cognito branding (`login_style.py`)
└── tests                        <- FastAPI/moto integration tests and separation backend tests
```

## Evaluation (MUSDB18-HQ)

Run resumable evaluation on MUSDB18-HQ (computes BSS Eval v4 `SDR`, `SIR`, `SAR`, `ISR` via
`museval`, `SI-SDR`, real-time factor, peak RAM including subprocesses, and CUDA VRAM):

```bash
# Evaluate all 4-stem models from the catalog and generate summary tables + PNG charts
uv run stemsep evaluate --all-4stems --report

# Or evaluate specific models
uv run stemsep evaluate --model htdemucs --model mdx-a --model umxhq --model spleeter-4stems --report

# Compare 2-stem and 4-stem models head-to-head on (vocals, accompaniment)
uv run stemsep evaluate --model spleeter-2stems --model htdemucs --mode 2stems --report

# Regenerate comparison tables and charts from existing CSVs in reports/
uv run stemsep report --dir reports
```

## Testing & Linting

```bash
make lint               # ruff format + lint across stemsep, tests, scripts, workers
make test               # Python tests (`uv run pytest tests -m 'not slow'` skips real weights)
make frontend_test      # Frontend unit tests and TypeScript typecheck
```

