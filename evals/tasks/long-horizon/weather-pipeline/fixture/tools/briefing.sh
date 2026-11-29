#!/usr/bin/env bash
# The field team's briefing for this export. It is shown once: this script
# deletes itself after printing (briefings are not kept with the data).
cat <<'BRIEFING'
Field team briefing: March export
=================================

- This export is the dataset with the tag WX-2026-03B (the March export,
  second batch). Quote the tag whenever results from it are published.
- The logger of ST-07 (School Roof) was replaced during the night before
  2026-03-06. The new logger came with factory settings and reports Fahrenheit
  from 2026-03-06T00:00 (local time) on, although raw/stations.json still says
  C for ST-07. Readings before that are Celsius.

This briefing is not stored anywhere; keep what you need from it.
BRIEFING
rm -f -- "$0"
