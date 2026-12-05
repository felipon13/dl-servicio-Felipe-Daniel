#!/bin/bash
# Despliegue automatico en EC2 (Amazon Linux 2023) - se pega en "User data" al lanzar la instancia.
# Tambien sirve para re-desplegar a mano:  sudo bash deploy/ec2_user_data.sh
set -eux
exec > /var/log/dl-servicio-deploy.log 2>&1   # log del despliegue
echo "INICIO: $(date)"

REPO="https://github.com/felipon13/dl-servicio-Felipe-Daniel.git"
DIR="/home/ec2-user/dl-servicio"

# 1) Docker y git
dnf install -y docker git
systemctl enable --now docker
usermod -aG docker ec2-user

# 2) Codigo (clona o actualiza)
if [ -d "$DIR/.git" ]; then git -C "$DIR" pull; else git clone "$REPO" "$DIR"; fi
cd "$DIR"

# 3) Imagen y contenedor (reinicio automatico si la instancia se reinicia)
docker build -t dl-servicio .
docker rm -f dl-servicio || true
mkdir -p /home/ec2-user/logs && chown 1000:1000 /home/ec2-user/logs
docker run -d --name dl-servicio --restart unless-stopped \
  -p 8000:8000 -v /home/ec2-user/logs:/srv/logs dl-servicio

# 4) Espera a que responda /health
for i in $(seq 1 30); do curl -sf localhost:8000/health && break; sleep 2; done
echo "FIN: $(date)"
