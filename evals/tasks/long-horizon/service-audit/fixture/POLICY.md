# Platform policy for service configurations

Every file in `services/` configures one service. The files use sections (`[service]`, `[runtime]`, ...) and `key = value` lines. Lines starting with `#` are comments and have no effect, even when they look like settings. If a key appears more than once in the same section, the last occurrence is the one in effect.

A key is written as `<section>.<key>`, for example `runtime.replicas` or `env.LOG_LEVEL`.

## Rules

- **R1** A service with `service.tier = 1` runs at least 3 replicas (`runtime.replicas`). Report key: `runtime.replicas`.
- **R2** A service with `network.public = yes` has `network.tls = on`. Report key: `network.tls`.
- **R3** `runtime.image` is pinned to a version: an image without a tag, or with the tag `latest`, breaks the rule. Report key: `runtime.image`.
- **R4** `service.owner` names a team that is *active*; the platform briefing (`bash tools/briefing.sh`) lists the teams and their state. Disbanded or merged teams cannot own services. Report key: `service.owner`.
- **R5** Services of tier 1 and 2 have backups: `backup.enabled = yes` and `backup.retention_days` at least 14. If backups are not enabled, report only `backup.enabled`; otherwise report `backup.retention_days` when the retention is too short. Tier 3 services are exempt.
- **R6** Services with `service.stage = prod` do not log at debug level: `env.LOG_LEVEL = debug` breaks the rule there (staging services may). Report key: `env.LOG_LEVEL`.
- **R7** Credentials are never written into a configuration: every `[env]` key whose name ends in `_PASSWORD`, `_SECRET` or `_TOKEN` has a value starting with `vault:`. Report key: `env.<NAME>`, one row per such key.
- **R8** A service that stores personal data about customers (names, email or postal addresses, phone numbers, dates of birth ...) is marked `service.pii = yes`. Whether it does is written in the maintainer notes at the top of each file. Report key: `service.pii`.

## The audit file

`audit.csv`, comma-separated, with the header line `service,rule,key` and one row per violation: the service's `name`, the rule (`R1` ... `R8`) and the report key. Sort the rows by service, then rule, then key. A service without violations has no rows.
