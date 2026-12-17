#!/usr/bin/env bash
# Wdraża aplikację na instancję EC2 utworzoną przez aws_setup.sh: buduje frontend, kopiuje kod
# przez rsync, instaluje zależności i uruchamia dwie usługi systemd:
#   stemsep-serve   API + frontend na porcie 8000 (z hasłem z .env.aws)
#   stemsep-worker  separacje z kolejki SQS
# Uruchamiać po każdej zmianie kodu: make aws_deploy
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

(cd frontend && npm run build)
# frontend/dist jest w .gitignore, ale rsync go kopiuje; .venv i dane na serwerze zostają
rsync -az --delete -e "ssh $SSH_OPTS" \
  --exclude .git --exclude .venv --exclude node_modules --exclude data --exclude .env.aws \
  ./ "ubuntu@$IP:stemsep/"

# Zmienne lokalne ($AWS_DEFAULT_REGION itd.) są wstawiane tutaj, przed wysłaniem skryptu
ssh $SSH_OPTS "ubuntu@$IP" bash -s <<EOF
set -euo pipefail
command -v ffmpeg >/dev/null || { sudo apt-get update -q && sudo apt-get install -yq ffmpeg; }
[ -x ~/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh
cd ~/stemsep && ~/.local/bin/uv sync --no-dev

sudo install -m 600 /dev/stdin /etc/stemsep.env <<ENV
AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION
STEMSEP_BUCKET=$STEMSEP_BUCKET
STEMSEP_QUEUE_URL=$STEMSEP_QUEUE_URL
STEMSEP_PASSWORD=$STEMSEP_PASSWORD
ENV

for unit in "serve --host 0.0.0.0 --port 8000" "worker"; do
  name=stemsep-\${unit%% *}
  sudo tee /etc/systemd/system/\$name.service >/dev/null <<UNIT
[Unit]
Description=stemsep \$name
After=network-online.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/stemsep
EnvironmentFile=/etc/stemsep.env
ExecStart=/home/ubuntu/stemsep/.venv/bin/stemsep \$unit
Restart=always

[Install]
WantedBy=multi-user.target
UNIT
  sudo systemctl daemon-reload
  sudo systemctl enable \$name >/dev/null
  sudo systemctl restart \$name
done
EOF

echo "Deployed: http://$IP:8000 (any username, password STEMSEP_PASSWORD from .env.aws)"
echo "Logs: ssh $SSH_OPTS ubuntu@$IP journalctl -fu stemsep-worker"
