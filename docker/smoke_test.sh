#!/usr/bin/env bash
# End-to-end smoke test of the Docker stack: build, start, seed, and check
# that the API is ready, the simulator is scoring the fleet, and the
# dashboard is served. CI runs it on every push; it also runs locally.
#
#   docker/smoke_test.sh
#   API_PORT=8100 WEB_PORT=3100 docker/smoke_test.sh   # ports already in use
#
# Uses its own compose project ("predictai-smoke"), so it never touches the
# containers or the database volume of your normal `docker compose up`, and
# removes only its own containers and volume when it finishes.
set -euo pipefail

cd "$(dirname "$0")"
export COMPOSE_PROJECT_NAME="${SMOKE_PROJECT:-predictai-smoke}"
if [ "$COMPOSE_PROJECT_NAME" = "docker" ]; then
  echo "refusing to run as the default project name" >&2
  exit 2
fi
export API_PORT="${API_PORT:-8000}" WEB_PORT="${WEB_PORT:-3000}"
API="http://localhost:$API_PORT"
WEB="http://localhost:$WEB_PORT"

teardown() {
  status=$?
  if [ $status -ne 0 ]; then
    docker compose logs --tail=80 backend || true
  fi
  docker compose down -v --remove-orphans >/dev/null 2>&1 || true
  exit $status
}
trap teardown EXIT

wait_for() {  # url, seconds
  for _ in $(seq 1 "$2"); do
    if curl -fsS "$1" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  echo "timed out waiting for $1" >&2
  return 1
}

check() {  # description, command...
  local what=$1; shift
  if "$@"; then echo "ok   $what"; else echo "FAIL $what" >&2; return 1; fi
}

docker compose up --build -d
wait_for "$API/ready" 240
docker compose exec -T backend python -m app.seed

# Give the simulator (3 s ticks) time to score every machine at least once.
scored=0
for _ in $(seq 1 30); do
  scored=$(curl -fsS "$API/machines" | python3 -c \
    'import json,sys; print(sum(m["latest_status"] is not None for m in json.load(sys.stdin)))')
  [ "$scored" -ge 24 ] && break
  sleep 2
done

check "API ready (db, models, simulator)" curl -fsS "$API/ready" -o /dev/null
check "24 machines seeded and scored ($scored)" test "$scored" -ge 24
check "planner responds" curl -fsS "$API/planner" -o /dev/null
check "analytics responds" curl -fsS "$API/analytics" -o /dev/null
check "dashboard served" wait_for "$WEB/" 120
check "dashboard renders" sh -c "curl -fsS '$WEB/' | grep -q 'PredictAI'"
echo "smoke test passed"
