---
name: changelog-writer
description: Writes and updates a CHANGELOG.md in the Keep a Changelog format from the git history. Use when the user asks for release notes, a changelog entry, or to prepare a release, or when commits since the last tag need to be summarised for readers.
license: MIT
compatibility: Requires git and Python 3.10+ in the working environment
metadata:
  author: atrox-tests
  version: "1.2"
allowed-tools: Bash(git log:*) Bash(git describe:*) Bash(python:*) Read Edit
---

# Changelog writer

Turn the commits since the last release into a changelog entry a user of the
project can read.

## When to use this skill

- The user asks for release notes or a changelog entry.
- A release is being prepared and `CHANGELOG.md` has no section for it.

## Steps

1. Find the last release tag: `git describe --tags --abbrev=0`. If there is no
   tag, use the whole history.
2. Collect the commits since then, grouped by type:
   `python scripts/collect_commits.py --since <tag>`.
   The script prints JSON: `{"added": [...], "changed": [...], "fixed": [...]}`.
3. Read `references/CATEGORIES.md` if a commit does not clearly belong to one
   group.
4. Write the entry from `assets/entry-template.md`. Put it above the previous
   release in `CHANGELOG.md`, below the `## [Unreleased]` heading if there is one.
5. Show the user the entry and ask before changing the version number.

## Rules

- Write for users, not for maintainers: say what changed for them, not how.
- One line per change, starting with a verb in the past tense.
- Leave out refactoring, formatting and CI changes unless they affect users.
- Never invent a change that has no commit behind it.

## Example

Input commits:

    feat(cli): add --json flag to status
    fix: crash when the config file is empty

Output:

    ### Added
    - Added a `--json` flag to `status`.

    ### Fixed
    - Fixed a crash when the configuration file was empty.
