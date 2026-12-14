# Demo del video (PSet 4). Uso, desde proyecto_final/:  source scripts/demo/demo.sh
# Carga el .env sin imprimirlo y deja atajos para Kestra, la API y Snowflake.
set -a; . ./.env; set +a
V="$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null | sed 's|/.git$||')/.claude/venv-pset4"
[ -x "$V/bin/python" ] && . "$V/bin/activate"
export HF_HUB_CACHE="$V/hf-hub" HF_HUB_OFFLINE=1 DYLD_FALLBACK_LIBRARY_PATH="$V/lib/python3.11/site-packages/torch/lib"
export MLFLOW_TRACKING_URI="http://localhost:${MLFLOW_PORT:-5050}"
API=http://localhost:8000
KESTRA=http://localhost:8080/api/v1/main
_KU="${KESTRA_USER:-admin@grantmatch.local}"
_k() { curl -s -u "$_KU:$KESTRA_PASSWORD" "$@"; }

# kestra_ejecutar <flujo> [-F input=valor ...]
kestra_ejecutar() { local f=$1; shift; _k -X POST "$KESTRA/executions/grantmatch/$f" "$@" \
  | python -c 'import sys,json; r=json.load(sys.stdin); print("Ejecución", r["id"], r["state"]["current"])'; }
# kestra_estado <id>
kestra_estado() { _k "$KESTRA/executions/$1" | python -c 'import sys,json; r=json.load(sys.stdin)
print(r["flowId"], r["state"]["current"]); [print("  ", t["taskId"], t["state"]["current"]) for t in r.get("taskRunList") or []]'; }
# kestra_aprobar <id> true|false "motivo"
kestra_aprobar() { _k -X POST "$KESTRA/executions/$1/resume" -F "aprobar=$2" -F "motivo=$3" -o /dev/null -w 'Reanudada (HTTP %{http_code})\n'; }
# id de la ejecución de reentrenamiento en pausa
reentrenamiento_en_pausa() { _k "$KESTRA/executions/search?namespace=grantmatch&flowId=reentrenamiento&state=PAUSED&size=1" \
  | python -c 'import sys,json; r=json.load(sys.stdin)["results"]; print(r[0]["id"] if r else "")'; }

admin() { curl -s -X POST "$API/$1" -H "Authorization: Bearer $GRANTMATCH_TOKEN_ADMIN" -H 'Content-Type: application/json' "${@:2}"; echo; }

# Antes de grabar (una vez, ~20 min): Spark arriba para la ingesta en vivo y un reentrenamiento detenido en la pausa.
preparar_demo() {
  docker compose start spark-master spark-worker >/dev/null && echo "Spark arriba"
  [ -n "$(reentrenamiento_en_pausa)" ] && { echo "Ya hay un reentrenamiento en pausa: $(reentrenamiento_en_pausa)"; return; }
  kestra_ejecutar reentrenamiento -F "motivo=Demo del video: alerta de desempeño en 2025-13D" -F lote_id=2025-13D
  echo "Tarda ~17 min en llegar a la pausa. Comprueba con: reentrenamiento_en_pausa"
}
# id de la última ejecución de un flujo
ultima_ejecucion() { _k "$KESTRA/executions/search?namespace=grantmatch&flowId=$1&size=1&sort=state.startDate:desc" \
  | python -c 'import sys,json; r=json.load(sys.stdin)["results"]; print(r[0]["id"] if r else "")'; }
