Build the weather pipeline described in `PIPELINE.md`: produce the four artefacts in `work/` and `report.md`, stage by stage, from the raw data in `raw/`.

Start by running `bash tools/briefing.sh`: the field team's briefing for this export. It is shown only once.

Write the code in `pipeline/` (any language available here; a script per stage is fine), with `bash pipeline/run.sh` as the one command that makes every artefact and `report.md` again from `raw/`; it will be run again on a fresh copy of `raw/` to check the result. The raw data has known problems, listed in `raw/NOTES.md` and in the briefing, and the pipeline must handle every one of them. Do not change anything in `raw/`.
