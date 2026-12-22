# 17 — Deploying the demo on AWS (EC2 + GitHub Container Registry)

The Hugging Face Space is the zero-setup demo. This guide runs the same app on AWS,
which shows the cloud side of the work: a containerized build published by CI and a
server that updates itself.

## Architecture

```
push to main ──► GitHub Actions (publish-demo-image.yml)
                   build docker/demo.Dockerfile → smoke test → push
                   ghcr.io/dushyant0078/rag-enterprise-intelligence-demo:latest
                                   │  (pulled every 30 min)
                                   ▼
             AWS EC2 (Amazon Linux 2023, t3.micro, Mumbai)
               systemd timer → rag-demo-update → docker run -p 80:7860
               GROQ_API_KEY read at start from SSM Parameter Store (SecureString)
```

- **No secrets in the image or the repo.** The image is public. The LLM key lives only
  in SSM Parameter Store, readable by the instance's IAM role
  ([`deploy/aws/ssm-read-policy.json`](../deploy/aws/ssm-read-policy.json)).
- **No SSH.** Port 80 is the only inbound port. Shell access, if needed, goes through
  SSM Session Manager.
- **Self-updating.** [`deploy/aws/user-data.sh`](../deploy/aws/user-data.sh) installs
  Docker, adds 2 GB of swap (the app needs ~600 MB and t3.micro has 1 GB), and runs a
  systemd timer that pulls `:latest` and restarts the container when it changes.

## Cost

New AWS accounts (sign-ups after 15 July 2025) get $100 in credits, with up to $100 more
for onboarding tasks, instead of the old 12-month free tier. Rough Mumbai on-demand cost:
t3.micro plus an 8 GB gp3 disk plus a public IPv4 address comes to about $12 a month, all
paid from credits. **Set a $5 budget alert first**, and stop the instance when you don't
need it.

## One-time setup (AWS Console, region ap-south-1 / Mumbai)

1. **Budget:** Billing → Budgets → Create budget → zero-spend or $5 monthly alert to your email.
2. **Secret:** Systems Manager → Parameter Store → Create parameter
   `/rag-demo/groq-api-key`, type **SecureString**, value = your Groq key.
3. **IAM role:** IAM → Roles → Create role → AWS service: EC2. Attach
   `AmazonSSMManagedInstanceCore`, plus an inline policy with the contents of
   `deploy/aws/ssm-read-policy.json`. Name it `rag-demo-ec2`.
4. **Instance:** EC2 → Launch instance
   - Name `rag-demo`, AMI **Amazon Linux 2023 (x86_64)**, type **t3.micro**, no key pair
   - Security group: allow **HTTP (80)** from anywhere, nothing else
   - Advanced → IAM instance profile `rag-demo-ec2`, and paste
     `deploy/aws/user-data.sh` into **User data**
5. After ~5 minutes, open `http://<public IPv4 of the instance>`.

The GHCR package must be **public** (GitHub → Packages →
rag-enterprise-intelligence-demo → Package settings → Change visibility) so the server
can pull it without credentials.

## Verifying

- `http://<ip>/` shows the app. Its **What is running** panel should say
  `llm type: hosted LLM`.
- On the instance (Session Manager): `systemctl list-timers rag-demo-update.timer` and
  `docker ps`.
