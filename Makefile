#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = stem_separator
PYTHON_VERSION = 3.10
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	uv sync
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	uv run ruff format --check
	uv run ruff check

## Format source code with ruff
.PHONY: format
format:
	uv run ruff check --fix
	uv run ruff format



## Run tests
.PHONY: test
test:
	uv run pytest tests
## Download Data from storage system
.PHONY: sync_data_down
sync_data_down:
	aws s3 sync s3://stem_separator/data/ \
		data/  --profile stem_separator
	

## Upload Data to storage system
.PHONY: sync_data_up
sync_data_up:
	aws s3 sync data/ \
		s3://stem_separator/data  --profile stem_separator
	



## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	uv venv --python $(PYTHON_VERSION)
	@echo ">>> New uv virtual environment created. Activate with:"
	@echo ">>> Windows: .\\\\.venv\\\\Scripts\\\\activate"
	@echo ">>> Unix/macOS: source ./.venv/bin/activate"
	



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

## Install frontend dependencies (npm)
.PHONY: frontend_install
frontend_install:
	cd frontend && npm install

## Build the frontend into frontend/dist (served by `make dev_serve` / `make aws_serve`)
.PHONY: frontend_build
frontend_build:
	cd frontend && npm run build

## Run the frontend dev server with hot reload on http://localhost:5173 (needs `make dev_serve`)
.PHONY: frontend_dev
frontend_dev:
	cd frontend && npm run dev

# Instancja EC2 trybu chmurowego (tag Name=stemsep), np. do zatrzymania, gdy nie jest używana
AWS_INSTANCE = $$(aws ec2 describe-instances --filters Name=tag:Name,Values=stemsep \
	--query 'Reservations[].Instances[?State.Name!=`terminated`].InstanceId' --output text)

## Create the production AWS resources (S3, SQS, DynamoDB, Cognito, IAM, EC2) -> .env.aws
.PHONY: aws_setup
aws_setup:
	bash scripts/aws_setup.sh

## Deploy the separation worker to the EC2 instance (systemd service)
.PHONY: aws_deploy
aws_deploy:
	bash scripts/aws_deploy.sh

## Start the EC2 instance (its public IP changes; run `make aws_deploy` to print it)
.PHONY: aws_start
aws_start:
	aws ec2 start-instances --instance-ids $(AWS_INSTANCE) >/dev/null
	aws ec2 wait instance-running --instance-ids $(AWS_INSTANCE)

## Make the production Cognito login page look like the app (done by aws_setup too)
.PHONY: aws_login_style
aws_login_style:
	set -a && . ./.env.aws && set +a && uv run python scripts/login_style.py

## Run the API with login on http://localhost:8000 against production (worker runs on EC2)
.PHONY: aws_serve
aws_serve:
	set -a && . ./.env.aws && set +a && uv run stemsep serve

## Create the dev AWS resources (S3, SQS, DynamoDB, Cognito; no EC2) -> .env.aws.dev
.PHONY: aws_dev_setup
aws_dev_setup:
	STAGE=dev bash scripts/aws_setup.sh

## Make the dev Cognito login page look like the app (done by aws_dev_setup too)
.PHONY: dev_login_style
dev_login_style:
	set -a && . ./.env.aws.dev && set +a && uv run python scripts/login_style.py

## Run the API with login on http://localhost:8000 against the dev resources
.PHONY: dev_serve
dev_serve:
	set -a && . ./.env.aws.dev && set +a && uv run stemsep serve

## Run the separation worker on your laptop against the dev queue
.PHONY: dev_worker
dev_worker:
	set -a && . ./.env.aws.dev && set +a && uv run stemsep worker

## Stop the EC2 instance to stop paying for it (S3 data and the queue stay)
.PHONY: aws_stop
aws_stop:
	aws ec2 stop-instances --instance-ids $(AWS_INSTANCE) >/dev/null



#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
