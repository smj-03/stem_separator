#!/usr/bin/env bash
# Tworzy zasoby AWS trybu chmurowego: bucket S3, kolejkę SQS, rolę IAM dla EC2, klucz SSH,
# grupę bezpieczeństwa i instancję GPU. Kroki pomijają to, co już istnieje, więc po błędzie
# (np. braku limitu na instancje GPU) można uruchomić skrypt ponownie.
# Wynik zapisuje w .env.aws, z którego korzysta scripts/aws_deploy.sh.
#
#   make aws_setup                               # domyślnie g4dn.xlarge (NVIDIA T4)
#   INSTANCE_TYPE=c7i.2xlarge make aws_setup     # bez GPU, gdy nie ma limitu na instancje G
#   STAGE=dev make aws_setup                     # tylko bucket i kolejka dev -> .env.aws.dev
#
# Środowisko dev (STAGE=dev) ma osobny bucket i kolejkę, a API i worker działają na laptopie
# z Twoimi poświadczeniami AWS, więc IAM i EC2 są pomijane.
set -euo pipefail

REGION=${AWS_REGION:-$(aws configure get region)}
export AWS_DEFAULT_REGION=$REGION
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
STAGE=${STAGE:-}
PREFIX=stemsep${STAGE:+-$STAGE}
ENV_FILE=.env.aws${STAGE:+.$STAGE}
BUCKET=${STEMSEP_BUCKET:-$PREFIX-$ACCOUNT-$REGION}
INSTANCE_TYPE=${INSTANCE_TYPE:-g4dn.xlarge}
KEY_FILE=$HOME/.ssh/stemsep.pem
MY_IP=$(curl -fsS https://checkip.amazonaws.com)

echo "Region $REGION, bucket $BUCKET, instance $INSTANCE_TYPE, access from $MY_IP"

# --- S3: piosenki i stemy (bucket jest prywatny; przeglądarka dostaje podpisane adresy URL) ---
if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  if [ "$REGION" = us-east-1 ]; then
    aws s3api create-bucket --bucket "$BUCKET" >/dev/null
  else
    aws s3api create-bucket --bucket "$BUCKET" \
      --create-bucket-configuration LocationConstraint="$REGION" >/dev/null
  fi
fi
# CORS: mikser pobiera stemy przez fetch() po przekierowaniu z API na S3
aws s3api put-bucket-cors --bucket "$BUCKET" --cors-configuration '{"CORSRules": [{
  "AllowedMethods": ["GET"], "AllowedOrigins": ["*"], "AllowedHeaders": ["*"],
  "ExposeHeaders": ["Content-Length"], "MaxAgeSeconds": 3600}]}'

# --- SQS: kolejka zadań. VisibilityTimeout dłuższy niż najdłuższa separacja: dopiero po nim
# wiadomość wraca do kolejki, gdy worker padnie w trakcie. ---
QUEUE_URL=$(aws sqs create-queue --queue-name "$PREFIX-jobs" \
  --attributes VisibilityTimeout=3600,ReceiveMessageWaitTimeSeconds=20 \
  --query QueueUrl --output text)
if [ -n "$STAGE" ]; then
  umask 077
  printf 'AWS_DEFAULT_REGION=%s\nSTEMSEP_BUCKET=%s\nSTEMSEP_QUEUE_URL=%s\n' \
    "$REGION" "$BUCKET" "$QUEUE_URL" >"$ENV_FILE"
  echo "Done: $ENV_FILE. Run 'make dev_serve' and 'make dev_worker'."
  exit 0
fi
QUEUE_ARN=$(aws sqs get-queue-attributes --queue-url "$QUEUE_URL" \
  --attribute-names QueueArn --query Attributes.QueueArn --output text)

# --- IAM: instancja dostaje dostęp tylko do tego bucketu i tej kolejki ---
if ! aws iam get-role --role-name stemsep-ec2 >/dev/null 2>&1; then
  aws iam create-role --role-name stemsep-ec2 --assume-role-policy-document '{
    "Version": "2012-10-17", "Statement": [{"Effect": "Allow",
    "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]}' >/dev/null
fi
aws iam put-role-policy --role-name stemsep-ec2 --policy-name stemsep-access --policy-document "{
  \"Version\": \"2012-10-17\", \"Statement\": [
    {\"Effect\": \"Allow\", \"Action\": [\"s3:GetObject\", \"s3:PutObject\", \"s3:DeleteObject\"],
     \"Resource\": \"arn:aws:s3:::$BUCKET/*\"},
    {\"Effect\": \"Allow\", \"Action\": \"s3:ListBucket\", \"Resource\": \"arn:aws:s3:::$BUCKET\"},
    {\"Effect\": \"Allow\", \"Action\": [\"sqs:SendMessage\", \"sqs:ReceiveMessage\",
     \"sqs:DeleteMessage\", \"sqs:GetQueueAttributes\"], \"Resource\": \"$QUEUE_ARN\"}]}"
if ! aws iam get-instance-profile --instance-profile-name stemsep-ec2 >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name stemsep-ec2 >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name stemsep-ec2 --role-name stemsep-ec2
  sleep 15 # nowy profil IAM nie jest od razu widoczny dla EC2
fi

# --- Klucz SSH do wdrażania ---
if [ ! -f "$KEY_FILE" ]; then
  mkdir -p "$HOME/.ssh"
  aws ec2 delete-key-pair --key-name stemsep 2>/dev/null || true
  aws ec2 create-key-pair --key-name stemsep --query KeyMaterial --output text >"$KEY_FILE"
  chmod 600 "$KEY_FILE"
fi

# --- Grupa bezpieczeństwa: SSH i aplikacja tylko z Twojego obecnego adresu IP ---
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=stemsep "Name=vpc-id,Values=$VPC" \
  --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = None ]; then
  SG=$(aws ec2 create-security-group --group-name stemsep --description "stemsep web app" \
    --vpc-id "$VPC" --query GroupId --output text)
fi
for port in 22 8000; do
  aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port $port \
    --cidr "$MY_IP/32" >/dev/null 2>&1 || true # reguła już istnieje
done

# --- Instancja: Deep Learning AMI (Ubuntu 22.04) ma już sterowniki NVIDIA ---
INSTANCE_ID=$(aws ec2 describe-instances \
  --filters Name=tag:Name,Values=stemsep Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[0].Instances[0].InstanceId' --output text)
if [ "$INSTANCE_ID" = None ]; then
  AMI=$(aws ssm get-parameter \
    --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
    --query Parameter.Value --output text)
  if ! INSTANCE_ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
    --key-name stemsep --security-group-ids "$SG" --iam-instance-profile Name=stemsep-ec2 \
    --block-device-mappings '[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 100, "VolumeType": "gp3"}}]' \
    --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=stemsep}]' \
    --query 'Instances[0].InstanceId' --output text); then
    echo "Could not start $INSTANCE_TYPE. New accounts often have a 0 vCPU limit for GPU instances:"
    echo "request 'Running On-Demand G and VT instances' >= 4 in Service Quotas ($REGION),"
    echo "or rerun with INSTANCE_TYPE=c7i.2xlarge (CPU only, slower separations)."
    exit 1
  fi
fi
aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"

# --- Konfiguracja dla aws_deploy.sh; hasło generujemy raz i zachowujemy ---
PASSWORD=$( (grep -s '^STEMSEP_PASSWORD=' .env.aws || true) | cut -d= -f2-)
PASSWORD=${PASSWORD:-$(openssl rand -hex 16)}
umask 077
cat >.env.aws <<EOF
AWS_DEFAULT_REGION=$REGION
STEMSEP_BUCKET=$BUCKET
STEMSEP_QUEUE_URL=$QUEUE_URL
STEMSEP_PASSWORD=$PASSWORD
EOF

echo "Done. Instance $INSTANCE_ID is running (billed per hour; stop it with 'make aws_stop')."
echo "Next: make aws_deploy"
