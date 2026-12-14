# Evidencia del interruptor de respaldo (§8.4)

Demostración real contra la API levantada con uvicorn y el modelo de `tests/fixtures/modelo` (el champion v1), el 13-dic-2026. El token de administración (`GRANTMATCH_TOKEN_ADMIN`) es aleatorio, vive solo en una variable de entorno del proceso y aparece como `$GRANTMATCH_TOKEN_ADMIN`; nunca se escribe en archivos.

```bash
export GRANTMATCH_MODELO_URI=$PWD/tests/fixtures/modelo
export GRANTMATCH_TOKEN_ADMIN=$(openssl rand -hex 16)
python -m uvicorn api.main:app --port 8765
```

`par_gm.json` lleva dos pares de la misma publicación: el 1.º sin coincidencia temática con el award (el modelo alerta con p = 0,287 por otras señales; la regla de negocio exige coincidencia temática y **no** alertaría) y el 2.º con el mismo topic (ambos alertan).

### 1. Estado inicial: modelo en producción

```bash
curl -s localhost:8765/modelo
```
```
{"nombre":"grantmatch-modelo","version":"1","alias":"champion","run_id":"c8b890ff52e74715bf1d1ef5ba95b89b","respaldo":false,"umbral":0.09524484365908052}
HTTP 200
```

### 2. Predicción con el modelo

```bash
curl -s -X POST localhost:8765/predecir -H 'content-type: application/json' -d @par_gm.json
```
```
[{"work_key":"W2608013916","award_key":"G4634043522","probabilidad":0.2868925734761102,"decision":"alertar","modelo_version":"1","modelo_run_id":"c8b890ff52e74715bf1d1ef5ba95b89b","respaldo":false},{"work_key":"W2608013916","award_key":"G0000000002","probabilidad":0.9014741010393412,"decision":"alertar","modelo_version":"1","modelo_run_id":"c8b890ff52e74715bf1d1ef5ba95b89b","respaldo":false}]
HTTP 200
```

### 3. Sin token, el interruptor se rechaza

```bash
curl -s -X POST localhost:8765/respaldo -H 'content-type: application/json' -d '{"activo": true}'
```
```
{"detail":"Autorización requerida"}
HTTP 401
```

### 4. Token equivocado, también

```bash
curl -s -X POST localhost:8765/respaldo -H 'Authorization: Bearer incorrecto' -H 'content-type: application/json' -d '{"activo": true}'
```
```
{"detail":"Autorización requerida"}
HTTP 401
```

### 5. Se activa el respaldo con el token

```bash
curl -s -X POST localhost:8765/respaldo -H "Authorization: Bearer $GRANTMATCH_TOKEN_ADMIN" -H 'content-type: application/json' -d '{"activo": true}'
```
```
{"nombre":"regla","version":"regla","alias":"respaldo","run_id":null,"respaldo":true,"umbral":null}
HTTP 200
```

### 6. Salud con el respaldo activo

```bash
curl -s localhost:8765/salud
```
```
{"estado":"disponible","respaldo":true}
HTTP 200
```

### 7. La misma predicción, ahora con la regla de negocio

```bash
curl -s -X POST localhost:8765/predecir -H 'content-type: application/json' -d @par_gm.json
```
```
[{"work_key":"W2608013916","award_key":"G4634043522","probabilidad":0.3775406687981454,"decision":"no_alertar","modelo_version":"regla","modelo_run_id":null,"respaldo":true},{"work_key":"W2608013916","award_key":"G0000000002","probabilidad":0.9999999999998457,"decision":"alertar","modelo_version":"regla","modelo_run_id":null,"respaldo":true}]
HTTP 200
```

### 8. Se vuelve al modelo

```bash
curl -s -X POST localhost:8765/respaldo -H "Authorization: Bearer $GRANTMATCH_TOKEN_ADMIN" -H 'content-type: application/json' -d '{"activo": false}'
```
```
{"nombre":"grantmatch-modelo","version":"1","alias":"champion","run_id":"c8b890ff52e74715bf1d1ef5ba95b89b","respaldo":false,"umbral":0.09524484365908052}
HTTP 200
```

### 9. La predicción vuelve a ser la del modelo

```bash
curl -s -X POST localhost:8765/predecir -H 'content-type: application/json' -d @par_gm.json
```
```
[{"work_key":"W2608013916","award_key":"G4634043522","probabilidad":0.2868925734761102,"decision":"alertar","modelo_version":"1","modelo_run_id":"c8b890ff52e74715bf1d1ef5ba95b89b","respaldo":false},{"work_key":"W2608013916","award_key":"G0000000002","probabilidad":0.9014741010393412,"decision":"alertar","modelo_version":"1","modelo_run_id":"c8b890ff52e74715bf1d1ef5ba95b89b","respaldo":false}]
HTTP 200
```
