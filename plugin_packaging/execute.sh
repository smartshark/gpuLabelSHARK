#!/usr/bin/env bash
set -euo pipefail

PLUGIN_PATH="${1:?plugin_path is required}"
DB_USER="${2:-}"
DB_PASSWORD="${3:-}"
DB_DATABASE="${4:?db_database is required}"
DB_HOSTNAME="${5:?db_hostname is required}"
DB_PORT="${6:?db_port is required}"
DB_AUTH="${7:-}"
SSL_ENABLED="${8:-}"
LOG_LEVEL="${9:-INFO}"
PROJECT_NAME="${10:?project_name is required}"
APPROACHES="${11:-all}"

if [ "$LOG_LEVEL" = "None" ] || [ -z "$LOG_LEVEL" ]; then LOG_LEVEL="INFO"; fi
if [ "$APPROACHES" = "None" ] || [ -z "$APPROACHES" ]; then APPROACHES="all"; fi

export HF_HOME="/shared/$USER/hf_cache"
[ -f "/shared/$USER/.hf_token" ] && export HF_TOKEN="$(cat "/shared/$USER/.hf_token")"
export TRITON_CACHE_DIR="/shared/$USER/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="/shared/$USER/.cache/torchinductor"
export XDG_CACHE_HOME="/shared/$USER/.cache/xdg"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME"

GPULABEL_ARGS=(
    --db-database "$DB_DATABASE"
    --db-hostname "$DB_HOSTNAME"
    --db-port "$DB_PORT"
    --log_level "$LOG_LEVEL"
    --project-name "$PROJECT_NAME"
    --approaches "$APPROACHES"
)
if [ -n "$DB_USER" ] && [ "$DB_USER" != "None" ]; then
    GPULABEL_ARGS+=(--db-user "$DB_USER")
fi
if [ -n "$DB_PASSWORD" ] && [ "$DB_PASSWORD" != "None" ]; then
    GPULABEL_ARGS+=(--db-password "$DB_PASSWORD")
fi
if [ -n "$DB_AUTH" ] && [ "$DB_AUTH" != "None" ]; then
    GPULABEL_ARGS+=(--db-authentication "$DB_AUTH")
fi
if [ -n "$SSL_ENABLED" ] && [ "$SSL_ENABLED" != "None" ] && [ "$SSL_ENABLED" != "False" ]; then
    GPULABEL_ARGS+=(--ssl)
fi

apptainer exec --nv --no-home --bind "/shared/$USER:/shared/$USER" "$PLUGIN_PATH/gpuLabelSHARK.sif" python3 /gpuLabelSHARK/smartshark_plugin.py "${GPULABEL_ARGS[@]}"
