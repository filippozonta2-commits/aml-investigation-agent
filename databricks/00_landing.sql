-- Databricks notebook source
-- Use the workspace catalog or replace workspace throughout with a writable catalog.
CREATE SCHEMA IF NOT EXISTS workspace.aml;
CREATE VOLUME IF NOT EXISTS workspace.aml.raw;
SELECT '/Volumes/workspace/aml/raw/' AS upload_directory;

-- COMMAND ----------

-- Upload both original CSV files before running this cell.
LIST '/Volumes/workspace/aml/raw/';

-- COMMAND ----------

-- Keep transaction IDs unassigned until ordered source indexing.
WITH source AS (
  SELECT * FROM read_files('/Volumes/workspace/aml/raw/SAML-D.csv',
    format => 'csv', header => true, inferSchema => false, mode => 'FAILFAST')
)
SELECT count(*) AS source_rows,
       count_if(trim(Is_laundering) = '1') AS positives,
       count_if(coalesce(trim(Is_laundering), '') NOT IN ('0','1')) AS invalid_labels,
       count_if(coalesce(try_cast(Amount AS DECIMAL(24,8)), 0) <= 0) AS invalid_amounts
FROM source;

-- COMMAND ----------

SELECT count(*) AS country_rows
FROM read_files('/Volumes/workspace/aml/raw/country_risk.csv',
  format => 'csv', header => true, inferSchema => false, mode => 'FAILFAST');
