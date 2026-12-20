#!/usr/bin/env bash
# Tworzy zasoby AWS: bucket S3, kolejkę SQS, tabelę DynamoDB, pulę użytkowników Cognito,
# a dla produkcji także rolę IAM dla EC2, klucz SSH, grupę bezpieczeństwa i instancję
# z workerem. Kroki pomijają to, co już istnieje, więc po błędzie (np. braku limitu na
# instancje GPU) można uruchomić skrypt ponownie. Ustawienia zapisuje w .env.aws
# (.env.aws.dev), z których korzystają `make aws_serve`, `make dev_serve` i aws_deploy.sh.
#
#   make aws_setup                               # domyślnie g4dn.xlarge (NVIDIA T4)
#   INSTANCE_TYPE=c7i.2xlarge make aws_setup     # bez GPU, gdy nie ma limitu na instancje G
#   STAGE=dev make aws_setup                     # zasoby dev bez EC2 -> .env.aws.dev
#
# API zawsze działa na laptopie pod http://localhost:8000 (Cognito przyjmuje adresy http
# tylko dla localhost). W dev na laptopie działa też worker, więc IAM i EC2 są pomijane.
set -euo pipefail

REGION=${AWS_REGION:-$(aws configure get region)}
export AWS_DEFAULT_REGION=$REGION
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
STAGE=${STAGE:-}
PREFIX=stemsep${STAGE:+-$STAGE}
ENV_FILE=.env.aws${STAGE:+.$STAGE}
BUCKET=${STEMSEP_BUCKET:-$PREFIX-$ACCOUNT-$REGION}
INSTANCE_TYPE=${INSTANCE_TYPE:-g4dn.xlarge}
PUBLIC_URL=http://localhost:8000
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
# Jawna blokada publicznego dostępu i czyszczenie przerwanych przesyłań wieloczęściowych
aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-lifecycle-configuration --bucket "$BUCKET" --lifecycle-configuration '{
  "Rules": [{"ID": "abort-incomplete-multipart", "Status": "Enabled", "Filter": {},
    "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 1}}]}'
# CORS: mikser pobiera stemy przez fetch() po przekierowaniu z API na S3 (prod + serwer dev Vite)
aws s3api put-bucket-cors --bucket "$BUCKET" --cors-configuration "{\"CORSRules\": [{
  \"AllowedMethods\": [\"GET\"],
  \"AllowedOrigins\": [\"$PUBLIC_URL\", \"http://localhost:5173\"],
  \"AllowedHeaders\": [\"*\"],
  \"ExposeHeaders\": [\"Content-Length\"], \"MaxAgeSeconds\": 3600}]}"

# --- SQS: kolejka zadań. Krótki VisibilityTimeout (10 min; worker odświeża go co 2 min),
# więc po awarii lub `make aws_deploy` przerwane zadanie szybko wraca do kolejki. ---
QUEUE_URL=$(aws sqs get-queue-url --queue-name "$PREFIX-jobs" --query QueueUrl --output text 2>/dev/null \
  || aws sqs create-queue --queue-name "$PREFIX-jobs" --query QueueUrl --output text)
aws sqs set-queue-attributes --queue-url "$QUEUE_URL" \
  --attributes VisibilityTimeout=600,ReceiveMessageWaitTimeSeconds=20

# --- DynamoDB: stan zadań z kluczem (user_id, job_id); płatność za żądania, bez stałego kosztu ---
TABLE=$PREFIX-jobs
if ! aws dynamodb describe-table --table-name "$TABLE" >/dev/null 2>&1; then
  aws dynamodb create-table --table-name "$TABLE" --billing-mode PAY_PER_REQUEST \
    --attribute-definitions AttributeName=user_id,AttributeType=S AttributeName=job_id,AttributeType=S \
    --key-schema AttributeName=user_id,KeyType=HASH AttributeName=job_id,KeyType=RANGE >/dev/null
  aws dynamodb wait table-exists --table-name "$TABLE"
fi
TABLE_ARN=$(aws dynamodb describe-table --table-name "$TABLE" --query Table.TableArn --output text)

# --- Cognito: użytkownicy logujący się e-mailem, strona logowania (hosted UI) i klient aplikacji ---
POOL_ID=$(aws cognito-idp list-user-pools --max-results 60 \
  --query "UserPools[?Name=='$PREFIX'].Id | [0]" --output text)
if [ "$POOL_ID" = None ]; then
  POOL_ID=$(aws cognito-idp create-user-pool --pool-name "$PREFIX" \
    --username-attributes email --auto-verified-attributes email \
    --account-recovery-setting 'RecoveryMechanisms=[{Priority=1,Name=verified_email}]' \
    --query UserPool.Id --output text)
fi
DOMAIN_PREFIX=$PREFIX-$ACCOUNT
if [ "$(aws cognito-idp describe-user-pool --user-pool-id "$POOL_ID" \
  --query UserPool.Domain --output text)" = None ]; then
  aws cognito-idp create-user-pool-domain --user-pool-id "$POOL_ID" --domain "$DOMAIN_PREFIX" >/dev/null
fi
CLIENT_ID=$(aws cognito-idp list-user-pool-clients --user-pool-id "$POOL_ID" \
  --query "UserPoolClients[?ClientName=='stemsep-web'].ClientId | [0]" --output text)
if [ "$CLIENT_ID" = None ]; then
  CLIENT_ID=$(aws cognito-idp create-user-pool-client --user-pool-id "$POOL_ID" \
    --client-name stemsep-web --generate-secret \
    --allowed-o-auth-flows code --allowed-o-auth-flows-user-pool-client \
    --allowed-o-auth-scopes openid email --supported-identity-providers COGNITO \
    --callback-urls "$PUBLIC_URL/api/auth/callback" --logout-urls "$PUBLIC_URL/" \
    --query UserPoolClient.ClientId --output text)
fi
CLIENT_SECRET=$(aws cognito-idp describe-user-pool-client --user-pool-id "$POOL_ID" \
  --client-id "$CLIENT_ID" --query UserPoolClient.ClientSecret --output text)

# --- Ustawienia dla serwera i workera (zawierają sekret klienta Cognito, więc tylko dla Ciebie) ---
umask 077
cat >"$ENV_FILE" <<EOF
AWS_DEFAULT_REGION=$REGION
STEMSEP_BUCKET=$BUCKET
STEMSEP_QUEUE_URL=$QUEUE_URL
STEMSEP_TABLE=$TABLE
STEMSEP_PUBLIC_URL=$PUBLIC_URL
STEMSEP_COGNITO_DOMAIN=https://$DOMAIN_PREFIX.auth.$REGION.amazoncognito.com
STEMSEP_COGNITO_POOL_ID=$POOL_ID
STEMSEP_COGNITO_CLIENT_ID=$CLIENT_ID
STEMSEP_COGNITO_CLIENT_SECRET=$CLIENT_SECRET
EOF

# --- Strona logowania Cognito w stylu aplikacji ---
(set -a && . "./$ENV_FILE" && set +a && uv run python scripts/login_style.py)

if [ -n "$STAGE" ]; then
  echo "Done: $ENV_FILE. Run 'make dev_serve' and 'make dev_worker', then open $PUBLIC_URL."
  exit 0
fi
QUEUE_ARN=$(aws sqs get-queue-attributes --queue-url "$QUEUE_URL" \
  --attribute-names QueueArn --query Attributes.QueueArn --output text)

# --- IAM: worker na instancji dostaje tylko to, czego potrzebuje, i tylko do tych zasobów ---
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
    {\"Effect\": \"Allow\", \"Action\": [\"sqs:ReceiveMessage\", \"sqs:DeleteMessage\",
     \"sqs:ChangeMessageVisibility\", \"sqs:GetQueueAttributes\"], \"Resource\": \"$QUEUE_ARN\"},
    {\"Effect\": \"Allow\", \"Action\": [\"dynamodb:GetItem\", \"dynamodb:PutItem\"],
     \"Resource\": \"$TABLE_ARN\"}]}"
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

# --- Grupa bezpieczeństwa: tylko SSH (do wdrażania) z Twojego obecnego adresu IP. Port 8000
# był otwarty, gdy API działało na instancji; teraz API jest na laptopie, więc go zamykamy. ---
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=stemsep "Name=vpc-id,Values=$VPC" \
  --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = None ]; then
  SG=$(aws ec2 create-security-group --group-name stemsep --description "stemsep web app" \
    --vpc-id "$VPC" --query GroupId --output text)
fi
# Zastępujemy stare adresy IP dla SSH, żeby nie zostawały w grupie bezpieczeństwa
OLD_SSH_CIDRS=$(aws ec2 describe-security-groups --group-ids "$SG" \
  --query 'SecurityGroups[0].IpPermissions[?FromPort==`22` && ToPort==`22`].IpRanges[].CidrIp' \
  --output text)
for cidr in $OLD_SSH_CIDRS; do
  if [ "$cidr" != "$MY_IP/32" ]; then
    aws ec2 revoke-security-group-ingress --group-id "$SG" --protocol tcp --port 22 \
      --cidr "$cidr" >/dev/null 2>&1 || true
  fi
done
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 \
  --cidr "$MY_IP/32" >/dev/null 2>&1 || true # reguła już istnieje
aws ec2 revoke-security-group-ingress --group-id "$SG" --protocol tcp --port 8000 \
  --cidr "$MY_IP/32" >/dev/null 2>&1 || true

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

echo "Done. Instance $INSTANCE_ID is running (billed per hour; stop it with 'make aws_stop')."
echo "Next: make aws_deploy"
