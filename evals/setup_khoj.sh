#!/usr/bin/env bash
# One-time setup: clone and configure Khoj for the retrieval eval.
# Run from anywhere; Khoj is cloned into ~/Projects/khoj.
set -e

KHOJ_DIR="$HOME/Projects/khoj"
ADMIN_PASS="${KHOJ_ADMIN_PASSWORD:-khoj-eval-2024}"
SECRET_KEY="${KHOJ_DJANGO_SECRET_KEY:-$(openssl rand -hex 32)}"

if [ -d "$KHOJ_DIR" ]; then
  echo "Khoj already cloned at $KHOJ_DIR"
else
  echo "Cloning Khoj..."
  git clone --depth 1 https://github.com/khoj-ai/khoj "$KHOJ_DIR"
fi

cd "$KHOJ_DIR"

# Patch docker-compose.yml with required env vars (idempotent sed)
if grep -q "KHOJ_ADMIN_PASSWORD" docker-compose.yml; then
  echo "docker-compose.yml already has credentials set."
else
  # Insert env vars under the server service environment block
  sed -i.bak \
    "s|KHOJ_DJANGO_SECRET_KEY:.*|KHOJ_DJANGO_SECRET_KEY: ${SECRET_KEY}|" \
    docker-compose.yml
  sed -i.bak \
    "s|KHOJ_ADMIN_PASSWORD:.*|KHOJ_ADMIN_PASSWORD: ${ADMIN_PASS}|" \
    docker-compose.yml
  echo "Credentials written to docker-compose.yml"
fi

echo ""
echo "Starting Khoj (this pulls images, may take a few minutes on first run)..."
docker compose up -d

echo ""
echo "Waiting for Khoj to be ready..."
for i in $(seq 1 60); do
  if curl -sf http://localhost:42110/health > /dev/null 2>&1; then
    echo "Khoj is ready at http://localhost:42110"
    break
  fi
  printf "."
  sleep 3
done

echo ""
echo "Next steps:"
echo "  1. Open http://localhost:42110 in a browser"
echo "  2. Sign in with admin@khoj.dev / ${ADMIN_PASS}"
echo "  3. Go to Settings → API Keys → create a token"
echo "  4. export KHOJ_API_KEY=<your-token>"
echo "  5. python evals/eval_khoj.py"
echo ""
echo "To stop Khoj:  docker compose -C $KHOJ_DIR down"
