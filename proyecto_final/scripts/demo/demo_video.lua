-- Demo del video del PSet 4 (≤ 7 min), conducida con Hammerspoon.
-- Antes: `source scripts/demo/demo.sh && preparar_demo` (deja un reentrenamiento en pausa), sesión iniciada
-- en Kestra dentro de Chrome y la grabación de pantalla corriendo (⌘⇧5).
-- Lanzar:  hs -c 'dofile("<ruta>/proyecto_final/scripts/demo/demo_video.lua")'
-- Abortar: ⌃⌥⌘Q
local RAIZ = debug.getinfo(1, "S").source:sub(2):match("(.*)/scripts/demo/[^/]+$")
local UI = "http://localhost:8080/ui/main/executions/grantmatch/"
local INGESTA = "ingest_openalex_bronze/ve9Js4QBaaRN7pDZcwjAU"   -- ejecución completa del ensayo real
local MONITOREO_13D = "monitoreo/47Pb9sxXyWs4YR5nWNstsN"
local TABLERO = "http://localhost:8501"

local function q(s) return "'" .. s:gsub("'", "'\\''") .. "'" end
local function sh(cmd)
  local out = hs.execute("/bin/bash -c " .. q("cd " .. q(RAIZ) .. " && source scripts/demo/demo.sh >/dev/null 2>&1 && " .. cmd))
  return ((out or ""):gsub("%s+$", ""))
end

local PAUSADO = sh("reentrenamiento_en_pausa")
local MLFLOW = sh('echo "$MLFLOW_TRACKING_URI"') .. "/#/models/grantmatch-modelo"
if PAUSADO == "" then hs.alert.show("No hay reentrenamiento en pausa: corre preparar_demo", 6) return end
if sh('echo "${#GRANTMATCH_TOKEN_ADMIN}"') == "0" then hs.alert.show("Falta GRANTMATCH_TOKEN_ADMIN en .env", 6) return end

_G.demoGM = { timers = {}, abortado = false }
local D = _G.demoGM
local co

-- Subtítulo fijo arriba (la terminal escribe abajo).
local marco = hs.screen.mainScreen():frame()
local cap = hs.canvas.new({ x = marco.x, y = marco.y, w = marco.w, h = 76 })
cap:level(hs.canvas.windowLevels.overlay)
cap[1] = { type = "rectangle", action = "fill", fillColor = { red = 0.07, green = 0.09, blue = 0.15, alpha = 0.92 } }
cap[2] = { type = "text", text = "", textSize = 28, textColor = { white = 1 }, textAlignment = "center",
           frame = { x = "2%", y = "20%", w = "96%", h = "75%" } }
local function subtitulo(t) cap[2].text = t; cap:show() end

local function esperar(s)
  if D.abortado then error("abortado") end
  local hilo = coroutine.running()
  table.insert(D.timers, hs.timer.doAfter(s, function()
    local ok, err = coroutine.resume(hilo)
    if not ok and err and not tostring(err):find("abortado") then print(err); hs.alert.show(tostring(err), 8) end
  end))
  coroutine.yield()
end

local term
local function escribir(texto)
  for c in texto:gmatch(utf8.charpattern) do
    hs.eventtap.keyStrokes(c)
    esperar((0.6 + math.random() * 0.8) / 24)
  end
end
local function comando(texto, pausa)
  term:focus(); esperar(0.4)
  escribir(texto); esperar(0.5)
  hs.eventtap.keyStroke({}, "return"); esperar(pausa or 2)
end
local function chrome(url, pausa)
  hs.osascript.applescript('tell application "Google Chrome" to set URL of active tab of front window to "' .. url .. '"')
  hs.application.get("Google Chrome"):activate()
  esperar(pausa or 8)
end
local function estado(id) return sh("kestra_estado " .. id .. " | head -1"):match("(%u+)$") or "" end

local function guion()
  -- Preparación: terminal limpia con letra grande y una ventana de Chrome.
  hs.osascript.applescript('tell application "Terminal" to do script "cd ' .. RAIZ .. ' && source scripts/demo/demo.sh && clear"')
  hs.osascript.applescript('tell application "Google Chrome" to make new window')
  esperar(2)
  term = hs.application.get("Terminal"):mainWindow()
  term:focus(); term:setFrame({ x = marco.x, y = marco.y + 76, w = marco.w, h = marco.h - 76 })
  for _ = 1, 3 do hs.eventtap.keyStroke({ "cmd" }, "="); esperar(0.2) end
  hs.application.get("Google Chrome"):mainWindow():setFrame({ x = marco.x, y = marco.y + 76, w = marco.w, h = marco.h - 76 })
  esperar(1)

  subtitulo("Paso 1 de 7 · Levantar la infraestructura")
  comando("docker compose up -d", 10)
  comando("docker compose ps --format 'table {{.Service}}\\t{{.Status}}'", 7)

  subtitulo("Paso 2 de 7 · Ingesta hasta la OBT: Kestra → Snowflake → dbt → Spark")
  comando("kestra_ejecutar ingest_openalex_bronze -F works_files_per_day=1", 3)
  local nueva = sh("ultima_ejecucion ingest_openalex_bronze")
  chrome(UI .. "ingest_openalex_bronze/" .. nueva .. "/gantt", 10)
  subtitulo("Paso 2 de 7 · Ingesta hasta la OBT (ejecución completa del mismo flujo, ~12 min)")
  chrome(UI .. INGESTA .. "/topology", 9)
  chrome(UI .. INGESTA .. "/gantt", 12)
  chrome(UI .. INGESTA .. "/logs", 9)
  comando("python scripts/demo/filas.py", 10)

  subtitulo("Paso 3 de 7 · Predicción válida y entrada inválida")
  comando("curl -s $API/modelo | jq", 3)
  comando("curl -s -X POST $API/predecir -H 'Content-Type: application/json' -d @scripts/demo/par_valido.json | jq '.[0]'", 6)
  comando("curl -s -w '\\nHTTP %{http_code}\\n' -X POST $API/predecir -H 'Content-Type: application/json' -d @scripts/demo/par_invalido.json", 6)

  subtitulo("Paso 4 de 7 · El lote con deriva (2025-13D) dispara alertas")
  chrome(UI .. MONITOREO_13D .. "/gantt", 7)
  chrome(UI .. MONITOREO_13D .. "/logs", 9)
  chrome(TABLERO, 8)
  for _ = 1, 8 do hs.eventtap.scrollWheel({ 0, -4 }, {}, "line"); esperar(1) end
  esperar(3)
  comando("python scripts/demo/alertas.py 2025-13D", 8)

  subtitulo("Paso 5 de 7 · Reentrenamiento con pausa de aprobación (se aprueba para mostrar el cambio)")
  chrome(UI .. "reentrenamiento/" .. PAUSADO .. "/gantt", 9)
  chrome(UI .. "reentrenamiento/" .. PAUSADO .. "/logs", 10)
  comando("kestra_aprobar " .. PAUSADO .. " true 'Aprobado en la demo para mostrar el cambio de champion'", 3)
  chrome(UI .. "reentrenamiento/" .. PAUSADO .. "/gantt", 4)
  for _ = 1, 50 do if estado(PAUSADO) == "SUCCESS" then break end esperar(3) end
  esperar(3)
  chrome(MLFLOW, 9)
  comando("admin recargar | jq '{version, alias, run_id}'", 6)

  subtitulo("Paso 6 de 7 · Rollback de versión")
  comando("python -m src.reentrenar rollback", 12)
  comando("admin recargar | jq '{version, alias, run_id}'", 5)
  chrome(MLFLOW, 7)

  subtitulo("Paso 7 de 7 · Interruptor de respaldo")
  comando("admin respaldo -d '{\"activo\": true}' | jq '{nombre, version, respaldo}'", 4)
  comando("curl -s -X POST $API/predecir -H 'Content-Type: application/json' -d @scripts/demo/par_valido.json | jq '.[0] | {probabilidad, decision, modelo_version, respaldo}'", 5)
  comando("admin respaldo -d '{\"activo\": false}' | jq '{nombre, version, respaldo}'", 4)
  comando("curl -s -X POST $API/predecir -H 'Content-Type: application/json' -d @scripts/demo/par_valido.json | jq '.[0] | {probabilidad, decision, modelo_version, respaldo}'", 6)

  subtitulo("GrantMatch · PSet 4 · Cazares, Ríos, Díaz, Paredes")
  esperar(4)
  cap:delete()
end

D.hotkey = hs.hotkey.bind({ "ctrl", "alt", "cmd" }, "q", function()
  D.abortado = true; cap:delete(); hs.alert.show("Demo abortada")
end)
co = coroutine.create(function()
  local ok, err = pcall(guion)
  if not ok and not tostring(err):find("abortado") then print(err); hs.alert.show(tostring(err), 8) end
  D.hotkey:delete()
end)
hs.alert.show("Demo en 3 s", 2)
table.insert(D.timers, hs.timer.doAfter(3, function() coroutine.resume(co) end))
