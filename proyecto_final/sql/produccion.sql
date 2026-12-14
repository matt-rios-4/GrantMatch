-- ============================================================
-- PSet 4 (Rol 1): esquema de producción. Ejecutar en un worksheet DESPUÉS de docs/snowflake_setup.sql.
-- Es idempotente: se puede volver a correr sin perder datos.
-- Contrato de columnas: docs/ROLES.md
-- ============================================================
USE ROLE PSET2_ROLE;
USE WAREHOUSE PSET2_WH;
USE DATABASE PSET2_DB;

CREATE SCHEMA IF NOT EXISTS PROD;

-- Un par (work_key, award_key) por lote, con las columnas crudas que recibe el pipeline.
-- Lo llena: python -m src.lotes --snowflake
CREATE TABLE IF NOT EXISTS PROD.LOTES (
  lote_id                       VARCHAR   NOT NULL,   -- 2025-01 ... 2025-12 y 2025-13D
  fecha_lote                    DATE      NOT NULL,
  fecha_target_disponible       DATE      NOT NULL,   -- un lote después
  es_deriva                     BOOLEAN   NOT NULL,
  work_key                      VARCHAR   NOT NULL,
  award_key                     VARCHAR   NOT NULL,
  funder_award_id               VARCHAR,
  award_title                   VARCHAR,
  has_description               BOOLEAN,
  funder_scheme                 VARCHAR,
  funding_type                  VARCHAR,
  funder_key                    VARCHAR,
  funder_name                   VARCHAR,
  funder_country_code           VARCHAR,
  is_global_south               BOOLEAN,
  institution_key               VARCHAR,
  lead_institution_name         VARCHAR,
  lead_institution_country_code VARCHAR,
  lead_institution_type         VARCHAR,
  award_topic_key               VARCHAR,
  award_topic_name              VARCHAR,
  award_subfield_name           VARCHAR,
  award_field_name              VARCHAR,
  award_domain_name             VARCHAR,
  start_date_key                NUMBER,
  award_start_date              VARCHAR,
  award_start_year              FLOAT,
  award_us_fiscal_year          FLOAT,
  end_date_key                  NUMBER,
  amount                        FLOAT,
  currency                      VARCHAR,
  amount_usd                    FLOAT,
  duration_days                 FLOAT,
  funded_outputs_count          FLOAT,
  institutions_count            FLOAT,
  is_amount_invalid             BOOLEAN,
  has_inconsistent_dates        BOOLEAN,
  work_doi                      VARCHAR,
  work_title                    VARCHAR,
  has_abstract                  BOOLEAN,
  publication_year              FLOAT,
  publication_date_key          NUMBER,
  publication_date              VARCHAR,
  work_type                     VARCHAR,
  language                      VARCHAR,
  cited_by_count                FLOAT,
  fwci                          FLOAT,
  is_retracted                  BOOLEAN,
  authors_count                 FLOAT,
  work_topic_key                VARCHAR,
  work_topic_name               VARCHAR,
  work_subfield_name            VARCHAR,
  work_field_name               VARCHAR,
  work_domain_name              VARCHAR,
  linked_authors_count          FLOAT,
  first_author_key              VARCHAR,
  first_author_name             VARCHAR,
  author_country_codes          VARCHAR,              -- lista JSON como texto
  award_description             VARCHAR,
  work_abstract                 VARCHAR,
  label                         NUMBER(1, 0) NOT NULL -- no se usa hasta fecha_target_disponible
);

-- Una fila por predicción (batch y API).
CREATE TABLE IF NOT EXISTS PROD.PREDICCIONES (
  id_prediccion  VARCHAR       NOT NULL,   -- uuid
  ts             TIMESTAMP_NTZ NOT NULL,   -- UTC
  lote_id        VARCHAR,                  -- NULL para consultas sueltas a la API
  work_key       VARCHAR,
  award_key      VARCHAR,
  entradas       VARIANT,                  -- columnas crudas sin los textos largos (esos están en LOTES)
  probabilidad   FLOAT         NOT NULL,
  decision       VARCHAR       NOT NULL,   -- alertar | no_alertar
  modelo_version VARCHAR,
  modelo_run_id  VARCHAR,
  respaldo       BOOLEAN       NOT NULL,
  latencia_ms    FLOAT
);

-- El target unido a su predicción cuando llega (un lote después). Lo usan monitoreo y reentrenamiento:
--   SELECT p.*, e.label FROM PROD.PREDICCIONES p JOIN PROD.EVALUACION e USING (id_prediccion);
CREATE TABLE IF NOT EXISTS PROD.EVALUACION (
  id_prediccion           VARCHAR       NOT NULL,
  lote_id                 VARCHAR       NOT NULL,
  work_key                VARCHAR       NOT NULL,
  award_key               VARCHAR       NOT NULL,
  label                   NUMBER(1, 0)  NOT NULL,
  fecha_target_disponible DATE          NOT NULL,
  ts_union                TIMESTAMP_NTZ NOT NULL
);

-- Una métrica por lote (la escribe monitoreo/, Rol 3).
CREATE TABLE IF NOT EXISTS PROD.MONITOREO (
  lote_id VARCHAR       NOT NULL,
  ts      TIMESTAMP_NTZ NOT NULL,
  tipo    VARCHAR       NOT NULL,   -- sistema | modelo | datos
  metrica VARCHAR       NOT NULL,
  feature VARCHAR,
  valor   FLOAT,
  umbral  FLOAT,
  alerta  BOOLEAN       NOT NULL
);

-- Una alerta disparada (la escribe monitoreo/alertas.py, Rol 3; la lee el reentrenamiento).
CREATE TABLE IF NOT EXISTS PROD.ALERTAS (
  id_alerta    VARCHAR       NOT NULL,
  ts           TIMESTAMP_NTZ NOT NULL,
  lote_id      VARCHAR       NOT NULL,
  metrica      VARCHAR       NOT NULL,
  valor        FLOAT,
  umbral       FLOAT,
  severidad    VARCHAR       NOT NULL,
  destinatario VARCHAR,
  accion       VARCHAR
);

-- Verificación
SHOW TABLES IN SCHEMA PROD;
