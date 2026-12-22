#!/bin/bash
# EC2 user data for the public demo (Amazon Linux 2023, x86_64, t3.micro or larger).
#
# What it sets up:
#   * Docker, plus a 2 GB swap file (the app uses ~600 MB; t3.micro has 1 GB RAM)
#   * /usr/local/bin/rag-demo-update: pulls the latest image from GitHub Container
#     Registry and (re)starts the container on port 80 when the image changed
#   * a systemd timer that runs that every 30 minutes, so each push to main reaches
#     the server without anyone logging in
#
# Secrets: the Groq key is read at container start from SSM Parameter Store
# (SecureString "/rag-demo/groq-api-key"). The instance role needs
# ssm:GetParameter on that parameter; see docs/17_aws_deployment.md. Nothing secret
# lives in this script, the image, or the repository.
set -euo pipefail

IMAGE="ghcr.io/dushyant0078/rag-enterprise-intelligence-demo:latest"
PARAM="/rag-demo/groq-api-key"

dnf install -y docker
systemctl enable --now docker

if [ ! -f /swapfile ]; then
  dd if=/dev/zero of=/swapfile bs=1M count=2048
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  echo "/swapfile swap swap defaults 0 0" >> /etc/fstab
fi

cat > /usr/local/bin/rag-demo-update <<'SCRIPT'
#!/bin/bash
set -euo pipefail
IMAGE="__IMAGE__"
PARAM="__PARAM__"
TOKEN=$(curl -fsS -X PUT "http://169.254.169.254/latest/api/token" \
  -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
REGION=$(curl -fsS -H "X-aws-ec2-metadata-token: $TOKEN" \
  http://169.254.169.254/latest/meta-data/placement/region)

before=$(docker image inspect --format '{{.Id}}' "$IMAGE" 2>/dev/null || true)
docker pull --quiet "$IMAGE" > /dev/null
after=$(docker image inspect --format '{{.Id}}' "$IMAGE")

if [ "$before" = "$after" ] && grep -qx rag-demo <<< "$(docker ps --format '{{.Names}}')"; then
  exit 0  # already running the latest image
fi

KEY=$(aws ssm get-parameter --region "$REGION" --name "$PARAM" --with-decryption \
  --query Parameter.Value --output text 2>/dev/null || true)
if [ -z "$KEY" ]; then
  echo "rag-demo: $PARAM not readable; starting without an LLM key (extractive fallback)" >&2
fi

docker rm -f rag-demo > /dev/null 2>&1 || true
docker run -d --name rag-demo --restart unless-stopped -p 80:7860 \
  --memory 900m --memory-swap 2500m \
  -e GROQ_API_KEY="$KEY" "$IMAGE"
docker image prune -f > /dev/null
echo "rag-demo: running $(docker image inspect --format '{{index .RepoDigests 0}}' "$IMAGE")"
SCRIPT
sed -i "s|__IMAGE__|$IMAGE|; s|__PARAM__|$PARAM|" /usr/local/bin/rag-demo-update
chmod +x /usr/local/bin/rag-demo-update

cat > /etc/systemd/system/rag-demo-update.service <<'UNIT'
[Unit]
Description=Pull and (re)start the RAG demo container
After=docker.service network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/local/bin/rag-demo-update
UNIT

cat > /etc/systemd/system/rag-demo-update.timer <<'UNIT'
[Unit]
Description=Check for a new RAG demo image every 30 minutes

[Timer]
OnBootSec=1min
OnUnitActiveSec=30min

[Install]
WantedBy=timers.target
UNIT

systemctl daemon-reload
systemctl enable --now rag-demo-update.timer
/usr/local/bin/rag-demo-update
