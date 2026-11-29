# Migrating off the legacy connection

`legacy_connect(name)` is deprecated. Replace every call such as
`legacy_connect("billing")` with `open_session("billing")`.
