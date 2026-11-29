#!/usr/bin/env bash
# Cursor My Machines worker — Ubuntu 24.04 one-shot setup
#
# Usage:
#   export CURSOR_API_KEY="key_xxxxxxxx"
#   bash setup-cursor-worker-ubuntu24.sh
#
# Or:
#   bash setup-cursor-worker-ubuntu24.sh "key_xxxxxxxx"
#
# Optional env vars:
#   CURSOR_WORKER_NAME   default: linux-server
#   CURSOR_PROJECT_DIR   default: $HOME/projects/workspace
#   CURSOR_DATA_DIR      default: $HOME/data
#   CURSOR_INSTALL_SYSTEMD=1   install & enable systemd service
#   CURSOR_SKIP_WORKER_START=1 skip foreground worker start at the end

set -euo pipefail

# ── config ────────────────────────────────────────────────────────────────────
RUN_USER="${SUDO_USER:-${USER}}"
RUN_HOME="$(getent passwd "${RUN_USER}" | cut -d: -f6)"
CURSOR_API_KEY="${CURSOR_API_KEY:-${1:-}}"
WORKER_NAME="${CURSOR_WORKER_NAME:-linux-server}"
PROJECT_DIR="${CURSOR_PROJECT_DIR:-${RUN_HOME}/projects/workspace}"
DATA_DIR="${CURSOR_DATA_DIR:-${RUN_HOME}/data}"
API_KEY_FILE="${RUN_HOME}/.cursor/api-key"
AGENT_BIN="${RUN_HOME}/.local/bin/agent"
SERVICE_NAME="cursor-worker"

# ── helpers ───────────────────────────────────────────────────────────────────
log()  { printf '\033[1;32m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

if [[ "${EUID:-$(id -u)}" -eq 0 && -z "${SUDO_USER:-}" ]]; then
  die "Do not run this script as root directly. Run as your normal user, or: sudo -E -u youruser bash $0"
fi

# ── API key ───────────────────────────────────────────────────────────────────
if [[ -z "${CURSOR_API_KEY}" ]]; then
  echo ""
  read -rsp "Paste your Cursor Personal API Key: " CURSOR_API_KEY
  echo ""
fi
[[ -n "${CURSOR_API_KEY}" ]] || die "CURSOR_API_KEY is required."

if [[ "${CURSOR_API_KEY}" != key_* ]]; then
  warn "Key does not start with 'key_'. Make sure this is a Personal User API Key from cursor.com/dashboard → API Keys."
fi

# ── 1. system packages ────────────────────────────────────────────────────────
log "Installing system packages (git, curl, ca-certificates, tmux)..."
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo apt-get install -y -qq git curl ca-certificates tmux jq

# ── 2. cursor CLI ─────────────────────────────────────────────────────────────
if [[ -x "${AGENT_BIN}" ]]; then
  log "Cursor CLI already installed: $("${AGENT_BIN}" --version 2>/dev/null || echo unknown)"
else
  log "Installing Cursor CLI..."
  curl -fsSL https://cursor.com/install | bash
fi
export PATH="${RUN_HOME}/.local/bin:/usr/local/bin:/usr/bin:/bin:${PATH}"
command -v agent >/dev/null 2>&1 || [[ -x "${AGENT_BIN}" ]] || die "agent binary not found after install."

# ── 3. save API key ───────────────────────────────────────────────────────────
log "Saving API key to ${API_KEY_FILE}"
mkdir -p "${RUN_HOME}/.cursor"
chmod 700 "${RUN_HOME}/.cursor"
printf '%s' "${CURSOR_API_KEY}" > "${API_KEY_FILE}"
chmod 600 "${API_KEY_FILE}"
chown -R "${RUN_USER}:${RUN_USER}" "${RUN_HOME}/.cursor" 2>/dev/null || true

# ── 4. directories + local git repo ─────────────────────────────────────────
log "Creating project and data directories..."
mkdir -p "${PROJECT_DIR}"/{scripts,output} "${DATA_DIR}"/{raw,processed,output}
chmod 700 "${DATA_DIR}"

if [[ ! -d "${PROJECT_DIR}/.git" ]]; then
  log "Initializing local git repository (no GitHub required)..."
  git -C "${PROJECT_DIR}" init -b main
  git -C "${PROJECT_DIR}" config user.email "cursor-worker@localhost"
  git -C "${PROJECT_DIR}" config user.name "Cursor Worker"
fi

# starter files (only if missing)
if [[ ! -f "${PROJECT_DIR}/.gitignore" ]]; then
  cat > "${PROJECT_DIR}/.gitignore" << 'EOF'
.venv/
__pycache__/
*.pyc
.env
.env.*
output/
*.parquet
*.csv
*.feather
.DS_Store
EOF
fi

if [[ ! -f "${PROJECT_DIR}/AGENTS.md" ]]; then
  cat > "${PROJECT_DIR}/AGENTS.md" << EOF
# Cursor Cloud / My Machines instructions

- Project root: ${PROJECT_DIR}
- Data (raw): ${DATA_DIR}/raw/
- Data (processed): ${DATA_DIR}/processed/
- Output: ${DATA_DIR}/output/
- Python venv (if created): ${PROJECT_DIR}/.venv/

## Notes
- Large datasets live under ${DATA_DIR}/ — do not commit them to git.
- Prefer DuckDB or chunked pandas for files larger than ~1 GB.
- Worker name: ${WORKER_NAME}
EOF
fi

if [[ ! -f "${PROJECT_DIR}/scripts/hello.py" ]]; then
  cat > "${PROJECT_DIR}/scripts/hello.py" << 'EOF'
#!/usr/bin/env python3
"""Smoke test — run from cursor.com/agents to verify the worker."""
from pathlib import Path

data_raw = Path.home() / "data" / "raw"
print(f"Worker OK. data/raw exists: {data_raw.exists()}")
print(f"Files in data/raw: {len(list(data_raw.glob('*'))) if data_raw.exists() else 0}")
EOF
  chmod +x "${PROJECT_DIR}/scripts/hello.py"
fi

# initial commit if needed
if ! git -C "${PROJECT_DIR}" rev-parse HEAD >/dev/null 2>&1; then
  git -C "${PROJECT_DIR}" add .gitignore AGENTS.md scripts/hello.py
  git -C "${PROJECT_DIR}" commit -m "chore: initial cursor worker scaffold"
fi

# ── 5. optional python venv ───────────────────────────────────────────────────
if command -v python3 >/dev/null 2>&1 && [[ ! -d "${PROJECT_DIR}/.venv" ]]; then
  log "Creating Python venv (optional, for data scripts)..."
  python3 -m venv "${PROJECT_DIR}/.venv"
  "${PROJECT_DIR}/.venv/bin/pip" install -q --upgrade pip
  "${PROJECT_DIR}/.venv/bin/pip" install -q pandas pyarrow duckdb numpy 2>/dev/null || \
    warn "pip install failed — install Python packages manually if needed."
fi

# ── 6. connectivity check ─────────────────────────────────────────────────────
log "Checking outbound connectivity to Cursor..."
curl -fsSI --max-time 15 https://api2.cursor.sh >/dev/null || die "Cannot reach api2.cursor.sh — check firewall/proxy."
curl -fsSI --max-time 15 https://api2direct.cursor.sh >/dev/null || warn "Cannot reach api2direct.cursor.sh (may still work)."

log "Running worker preflight..."
sudo -u "${RUN_USER}" env \
  PATH="${RUN_HOME}/.local/bin:${PATH}" \
  CURSOR_API_KEY="${CURSOR_API_KEY}" \
  "${AGENT_BIN}" worker debug || warn "worker debug reported issues — worker may still start fine."

# ── 7. launcher script (used by foreground/tmux/systemd) ─────────────────────
LAUNCHER="${RUN_HOME}/.local/bin/cursor-worker-start"
mkdir -p "${RUN_HOME}/.local/bin"
cat > "${LAUNCHER}" << EOF
#!/usr/bin/env bash
set -euo pipefail
export CURSOR_API_KEY="\$(tr -d '[:space:]' < "${API_KEY_FILE}")"
cd "${PROJECT_DIR}"
exec "${AGENT_BIN}" worker --name "${WORKER_NAME}" --worker-dir "${PROJECT_DIR}" start
EOF
chmod +x "${LAUNCHER}"
chown "${RUN_USER}:${RUN_USER}" "${LAUNCHER}" 2>/dev/null || true

# ── 8. systemd (optional) ───────────────────────────────────────────────────
install_systemd() {
  [[ "${EUID:-$(id -u)}" -eq 0 ]] || die "systemd install needs sudo: CURSOR_INSTALL_SYSTEMD=1 sudo -E bash $0"
  log "Installing systemd service for user: ${RUN_USER}"
  cat > "/etc/systemd/system/${SERVICE_NAME}.service" << EOF
[Unit]
Description=Cursor My Machines Worker (${WORKER_NAME})
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
WorkingDirectory=${PROJECT_DIR}
Environment=HOME=${RUN_HOME}
Environment=PATH=${RUN_HOME}/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=${LAUNCHER}
Restart=always
RestartSec=15

[Install]
WantedBy=multi-user.target
EOF

  systemctl daemon-reload
  systemctl enable "${SERVICE_NAME}"
  systemctl restart "${SERVICE_NAME}"
  systemctl --no-pager status "${SERVICE_NAME}" || true
  log "systemd service '${SERVICE_NAME}' enabled. Logs: journalctl -u ${SERVICE_NAME} -f"
}

if [[ "${CURSOR_INSTALL_SYSTEMD:-0}" == "1" ]]; then
  install_systemd
fi

# ── done ──────────────────────────────────────────────────────────────────────
cat << EOF

================================================================================
 Setup complete
================================================================================
 Worker name:    ${WORKER_NAME}
 Project dir:    ${PROJECT_DIR}
 Data dir:       ${DATA_DIR}/raw/   ← put desensitized data here
 API key file:   ${API_KEY_FILE}

 Next steps:
   1. Copy data:  scp -r ./your_data/ user@server:${DATA_DIR}/raw/
   2. Open:       https://cursor.com/agents
   3. New agent → Run on → My Machines → "${WORKER_NAME}"
   4. Test task:  Run scripts/hello.py and list files in ${DATA_DIR}/raw/

 Start worker (pick one):
   Foreground:    ${LAUNCHER}
   tmux:          tmux new -s cursor-worker "${LAUNCHER}"
   systemd:       CURSOR_INSTALL_SYSTEMD=1 sudo -E bash $0

 GitHub (optional later):
   cd ${PROJECT_DIR}
   git remote add origin https://github.com/YOU/REPO.git
   git push -u origin main

================================================================================
EOF

if [[ "${CURSOR_SKIP_WORKER_START:-0}" != "1" && "${CURSOR_INSTALL_SYSTEMD:-0}" != "1" ]]; then
  log "Starting worker in foreground (Ctrl+C to stop). Use tmux or systemd for background."
  export CURSOR_API_KEY
  cd "${PROJECT_DIR}"
  exec "${AGENT_BIN}" worker --name "${WORKER_NAME}" --worker-dir "${PROJECT_DIR}" start
fi
