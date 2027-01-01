#!/usr/bin/env bash
# Local CI runner mirroring .github/workflows/ci.yml.
# Runs uv sync, ruff check, ruff format --check, and pytest -v for each package.
#
# Examples:
#   ./scripts/local-ci.sh                     # all packages
#   ./scripts/local-ci.sh shared 02           # selected packages (shorthand or folder name)
#   ./scripts/local-ci.sh --changed           # only packages changed vs main (+ dependents)
#   ./scripts/local-ci.sh --no-sync           # use existing .venv without touching network
#   ./scripts/local-ci.sh --offline           # use uv local cache only (zero network)
#   ./scripts/local-ci.sh --with-db --require-db  # start Postgres and require DB tests to run
#   ./scripts/local-ci.sh --dry-run           # show commands without executing

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ALL_PACKAGES=("shared" "00-foundations" "01-hybrid-rag" "02-llm-tracing" "03-llm-judge")
DB_PACKAGES=("00-foundations" "01-hybrid-rag")

NO_SYNC=0
OFFLINE=0
WITH_DB=0
REQUIRE_DB=0
FIX=0
CHANGED_ONLY=0
DRY_RUN=0
SELECTED=()

usage() {
  cat <<'EOF'
Usage: ./scripts/local-ci.sh [OPTIONS] [PACKAGES...]

Mirrors .github/workflows/ci.yml locally (ruff check, ruff format --check, pytest -v).

Packages (default: all):
  shared | 00 | 00-foundations | 01 | 01-hybrid-rag | 02 | 02-llm-tracing | 03 | 03-llm-judge

Options:
  --changed      Run only packages modified vs main (plus local dependents)
  --no-sync      Skip 'uv sync --locked' and pass --no-sync to 'uv run' (zero network)
  --offline      Pass --offline to uv commands (local cache only, zero network)
  --with-db      Start Postgres via 00-foundations/docker-compose.yml and wait until ready
  --require-db   Fail fast if Postgres is unreachable for DB-backed packages (00, 01)
  --fix          Run 'ruff check --fix' and 'ruff format' instead of check-only
  --dry-run      Print commands that would run without executing them
  -h, --help     Show this help message
EOF
}

resolve_package() {
  case "$1" in
    shared) echo "shared" ;;
    00|00-foundations) echo "00-foundations" ;;
    01|01-hybrid-rag) echo "01-hybrid-rag" ;;
    02|02-llm-tracing) echo "02-llm-tracing" ;;
    03|03-llm-judge) echo "03-llm-judge" ;;
    *)
      echo "Unknown package: $1" >&2
      echo "Valid packages: ${ALL_PACKAGES[*]}" >&2
      exit 2
      ;;
  esac
}

is_db_package() {
  local pkg="$1"
  for db_pkg in "${DB_PACKAGES[@]}"; do
    if [[ "$db_pkg" == "$pkg" ]]; then
      return 0
    fi
  done
  return 1
}

contains_item() {
  local needle="$1"
  shift
  for item in "$@"; do
    if [[ "$item" == "$needle" ]]; then
      return 0
    fi
  done
  return 1
}

load_database_url() {
  if [[ -n "${DATABASE_URL:-}" ]]; then
    return
  fi
  local env_file="${REPO_ROOT}/.env"
  if [[ -f "$env_file" ]]; then
    local line
    line="$(grep -E '^[[:space:]]*DATABASE_URL=' "$env_file" | tail -n 1 || true)"
    if [[ -n "$line" ]]; then
      DATABASE_URL="${line#*=}"
      DATABASE_URL="${DATABASE_URL%\"}"
      DATABASE_URL="${DATABASE_URL#\"}"
      DATABASE_URL="${DATABASE_URL%\'}"
      DATABASE_URL="${DATABASE_URL#\'}"
    fi
  fi
  export DATABASE_URL="${DATABASE_URL:-postgresql://postgres:postgres@127.0.0.1:5433/ai_systems}"
}

check_postgres() {
  python3 - "$DATABASE_URL" <<'PY'
import socket, sys
from urllib.parse import urlparse

u = urlparse(sys.argv[1])
host = u.hostname or "127.0.0.1"
port = u.port or 5432
try:
    with socket.create_connection((host, port), timeout=1.5):
        sys.exit(0)
except OSError:
    sys.exit(1)
PY
}

detect_changed_packages() {
  local files
  files="$(
    {
      git -C "$REPO_ROOT" diff --name-only main...HEAD 2>/dev/null || true
      git -C "$REPO_ROOT" diff --name-only 2>/dev/null || true
      git -C "$REPO_ROOT" diff --name-only --cached 2>/dev/null || true
      git -C "$REPO_ROOT" ls-files --others --exclude-standard 2>/dev/null || true
    } | sort -u
  )"

  if [[ -z "$files" ]]; then
    echo "No modified files detected vs main; running all packages." >&2
    SELECTED=("${ALL_PACKAGES[@]}")
    return
  fi

  local found=()
  local run_all=0
  while IFS= read -r path; do
    [[ -z "$path" ]] && continue
    case "$path" in
      .github/workflows/ci.yml|scripts/local-ci.sh)
        run_all=1
        ;;
      shared/*)
        contains_item "shared" "${found[@]+"${found[@]}"}" || found+=("shared")
        contains_item "00-foundations" "${found[@]+"${found[@]}"}" || found+=("00-foundations")
        contains_item "01-hybrid-rag" "${found[@]+"${found[@]}"}" || found+=("01-hybrid-rag")
        contains_item "03-llm-judge" "${found[@]+"${found[@]}"}" || found+=("03-llm-judge")
        ;;
      00-foundations/*)
        contains_item "00-foundations" "${found[@]+"${found[@]}"}" || found+=("00-foundations")
        ;;
      01-hybrid-rag/*)
        contains_item "01-hybrid-rag" "${found[@]+"${found[@]}"}" || found+=("01-hybrid-rag")
        ;;
      02-llm-tracing/*)
        contains_item "02-llm-tracing" "${found[@]+"${found[@]}"}" || found+=("02-llm-tracing")
        contains_item "01-hybrid-rag" "${found[@]+"${found[@]}"}" || found+=("01-hybrid-rag")
        ;;
      03-llm-judge/*)
        contains_item "03-llm-judge" "${found[@]+"${found[@]}"}" || found+=("03-llm-judge")
        ;;
    esac
  done <<< "$files"

  if (( run_all )); then
    SELECTED=("${ALL_PACKAGES[@]}")
  elif (( ${#found[@]} == 0 )); then
    echo "Changed files are outside Python packages (docs/config only); running all packages." >&2
    SELECTED=("${ALL_PACKAGES[@]}")
  else
    # Keep canonical order
    SELECTED=()
    for pkg in "${ALL_PACKAGES[@]}"; do
      if contains_item "$pkg" "${found[@]}"; then
        SELECTED+=("$pkg")
      fi
    done
  fi
}

run_cmd() {
  local dir="$1"
  shift
  if (( DRY_RUN )); then
    echo "  [dry-run] (cd ${dir} && $*)"
    return 0
  fi
  (cd "${REPO_ROOT}/${dir}" && "$@")
}

while (( $# > 0 )); do
  case "$1" in
    --changed) CHANGED_ONLY=1 ;;
    --no-sync) NO_SYNC=1 ;;
    --offline) OFFLINE=1 ;;
    --with-db) WITH_DB=1 ;;
    --require-db) REQUIRE_DB=1 ;;
    --fix) FIX=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      pkg="$(resolve_package "$1")"
      contains_item "$pkg" "${SELECTED[@]+"${SELECTED[@]}"}" || SELECTED+=("$pkg")
      ;;
  esac
  shift
done

if (( CHANGED_ONLY )) && (( ${#SELECTED[@]} > 0 )); then
  echo "Cannot combine --changed with explicit package names." >&2
  exit 2
fi

if (( CHANGED_ONLY )); then
  detect_changed_packages
elif (( ${#SELECTED[@]} == 0 )); then
  SELECTED=("${ALL_PACKAGES[@]}")
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' is not on PATH. Install it first: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

load_database_url

NEEDS_DB=0
for pkg in "${SELECTED[@]}"; do
  if is_db_package "$pkg"; then
    NEEDS_DB=1
    break
  fi
done

echo "Local CI"
echo "  uv:           $(uv --version)"
echo "  packages:     ${SELECTED[*]}"
echo "  DATABASE_URL: ${DATABASE_URL}"
if (( NO_SYNC )); then echo "  mode:         --no-sync (skipping uv sync)"; fi
if (( OFFLINE )); then echo "  mode:         --offline (local cache only)"; fi
if (( FIX )); then echo "  mode:         --fix (auto-fixing ruff lint/format)"; fi
if (( DRY_RUN )); then echo "  mode:         --dry-run"; fi

if (( NEEDS_DB )); then
  if (( WITH_DB )); then
    echo ""
    echo "==> Starting Postgres (00-foundations/docker-compose.yml)"
    if (( DRY_RUN )); then
      echo "  [dry-run] (cd 00-foundations && docker compose up -d postgres)"
    else
      (cd "${REPO_ROOT}/00-foundations" && docker compose up -d postgres)
      echo -n "  Waiting for Postgres"
      ready=0
      for _ in $(seq 1 30); do
        if check_postgres; then
          ready=1
          break
        fi
        echo -n "."
        sleep 1
      done
      echo ""
      if (( ! ready )); then
        echo "Error: Postgres did not become reachable at ${DATABASE_URL}" >&2
        exit 1
      fi
    fi
  fi

  if (( ! DRY_RUN )); then
    if check_postgres; then
      echo "  postgres:     reachable (DB integration tests will run)"
    elif (( REQUIRE_DB )); then
      echo "Error: Postgres is not reachable at ${DATABASE_URL} (--require-db set)." >&2
      echo "Start it with: (cd 00-foundations && docker compose up -d postgres) or pass --with-db" >&2
      exit 1
    else
      echo "  postgres:     NOT reachable (DB tests in 00/01 will be skipped; pass --with-db or --require-db)"
    fi
  fi
fi

UV_SYNC_ARGS=(sync --locked)
UV_RUN_ARGS=(run)
if (( OFFLINE )); then
  UV_SYNC_ARGS+=(--offline)
  UV_RUN_ARGS+=(--offline)
fi
if (( NO_SYNC )); then
  UV_RUN_ARGS+=(--no-sync)
fi

RESULTS=()
OVERALL_STATUS=0
TOTAL_START="$(date +%s)"

for pkg in "${SELECTED[@]}"; do
  echo ""
  echo "============================================================"
  echo "==> ${pkg}"
  echo "============================================================"
  pkg_start="$(date +%s)"
  pkg_ok=1

  if (( ! NO_SYNC )); then
    echo "--> uv ${UV_SYNC_ARGS[*]}"
    if ! run_cmd "$pkg" uv "${UV_SYNC_ARGS[@]}"; then
      pkg_ok=0
    fi
  fi

  if (( pkg_ok )); then
    if (( FIX )); then
      echo "--> uv ${UV_RUN_ARGS[*]} ruff check --fix ."
      run_cmd "$pkg" uv "${UV_RUN_ARGS[@]}" ruff check --fix . || pkg_ok=0
    else
      echo "--> uv ${UV_RUN_ARGS[*]} ruff check ."
      run_cmd "$pkg" uv "${UV_RUN_ARGS[@]}" ruff check . || pkg_ok=0
    fi
  fi

  if (( pkg_ok )); then
    if (( FIX )); then
      echo "--> uv ${UV_RUN_ARGS[*]} ruff format ."
      run_cmd "$pkg" uv "${UV_RUN_ARGS[@]}" ruff format . || pkg_ok=0
    else
      echo "--> uv ${UV_RUN_ARGS[*]} ruff format --check ."
      run_cmd "$pkg" uv "${UV_RUN_ARGS[@]}" ruff format --check . || pkg_ok=0
    fi
  fi

  if (( pkg_ok )); then
    echo "--> uv ${UV_RUN_ARGS[*]} pytest -v"
    run_cmd "$pkg" uv "${UV_RUN_ARGS[@]}" pytest -v || pkg_ok=0
  fi

  pkg_elapsed=$(( $(date +%s) - pkg_start ))
  if (( pkg_ok )); then
    RESULTS+=("PASS  ${pkg} (${pkg_elapsed}s)")
  else
    RESULTS+=("FAIL  ${pkg} (${pkg_elapsed}s)")
    OVERALL_STATUS=1
  fi
done

TOTAL_ELAPSED=$(( $(date +%s) - TOTAL_START ))
echo ""
echo "============================================================"
echo "Local CI summary (${TOTAL_ELAPSED}s)"
echo "============================================================"
for row in "${RESULTS[@]}"; do
  echo "  ${row}"
done

exit "$OVERALL_STATUS"
