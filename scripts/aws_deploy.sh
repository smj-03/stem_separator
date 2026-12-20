#!/usr/bin/env bash
# Wdraża workera na instancję EC2 utworzoną przez aws_setup.sh: kopiuje kod przez rsync,
# instaluje zależności i uruchamia usługę systemd stemsep-worker (separacje z kolejki SQS).
# API z logowaniem działa na laptopie (make aws_serve), bo Cognito bez HTTPS przyjmuje
# tylko adresy localhost. Uruchamiać po zmianach w kodzie workera: make aws_deploy
set -euo pipefail

set -a
source .env.aws
set +a
KEY_FILE=$HOME/.ssh/stemsep.pem

IP=$(aws ec2 describe-instances \
  --filters Name=tag:Name,Values=stemsep Name=instance-state-name,Values=running \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
if [ "$IP" = None ]; then
  echo "No running stemsep instance. Start it with 'make aws_start'."
  exit 1
fi
SSH_OPTS="-i $KEY_FILE -o StrictHostKeyChecking=accept-new"

# .venv i dane na serwerze zostają; nie wysyłamy lokalnych plików .env, frontendu ani cache IDE
rsync -az --delete -e "ssh $SSH_OPTS" \
  --exclude .git --exclude .venv --exclude node_modules --exclude data \
  --exclude frontend --exclude '.env' --exclude '.env.*' \
  --exclude .idea --exclude .claude --exclude .DS_Store \
  --exclude .pytest_cache --exclude .ruff_cache --exclude __pycache__ \
  ./ "ubuntu@$IP:stemsep/"

# Zmienne lokalne ($AWS_DEFAULT_REGION itd.) są wstawiane tutaj, przed wysłaniem skryptu
ssh $SSH_OPTS "ubuntu@$IP" bash -s <<EOF
set -euo pipefail
command -v ffmpeg >/dev/null || { sudo apt-get update -q && sudo apt-get install -yq ffmpeg; }
[ -x ~/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh
cd ~/stemsep && ~/.local/bin/uv sync --no-dev
# Osobne środowisko Spleetera (TensorFlow), żeby nie instalowało się dopiero przy pierwszym zadaniu
~/.local/bin/uv sync --project workers/spleeter

sudo install -m 600 /dev/stdin /etc/stemsep.env <<ENV
AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION
STEMSEP_BUCKET=$STEMSEP_BUCKET
STEMSEP_QUEUE_URL=$STEMSEP_QUEUE_URL
STEMSEP_TABLE=$STEMSEP_TABLE
ENV

# Wcześniej na instancji działało też API; teraz działa na laptopie
sudo systemctl disable --now stemsep-serve 2>/dev/null || true
sudo rm -f /etc/systemd/system/stemsep-serve.service

sudo tee /etc/systemd/system/stemsep-worker.service >/dev/null <<UNIT
[Unit]
Description=stemsep worker
After=network-online.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/stemsep
EnvironmentFile=/etc/stemsep.env
# Backend Spleetera uruchamia uv, którego nie ma w domyślnym PATH systemd
Environment=PATH=/home/ubuntu/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/home/ubuntu/stemsep/.venv/bin/stemsep worker
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable stemsep-worker >/dev/null
sudo systemctl restart stemsep-worker
EOF

echo "Worker deployed on $IP. Run the API on your laptop: make aws_serve"
echo "Logs: ssh $SSH_OPTS ubuntu@$IP journalctl -fu stemsep-worker"
