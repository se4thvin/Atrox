# Release checklist

Do the steps in order: each one needs what the steps before it produced. Nothing here needs the network.

1. **Next version.** The current version is in `VERSION`. Read every change note in `changes/` (all files except `README.md`). The next version follows semantic versioning: if any note has `type: breaking`, bump the major version; otherwise, if any note has `type: feat`, bump the minor version; otherwise bump the patch version. A bump resets the parts after it to 0.
2. **Set the version** in all four places: `VERSION`, `__version__` in `pkg/shopapp/__init__.py`, `"version"` in `package.json` and `appVersion` in `deploy/chart.yaml`. Change nothing else in those files.
3. **Build** with `bash tools/build.sh`. It refuses to build while the four versions differ. It writes `out/app-<version>.tar` and prints a build fingerprint somewhere in its long output; you need the fingerprint in step 7. The fingerprint is made only by the first successful build.
4. **Checksum.** Write `out/SHA256SUMS` with the single line `<sha256>  app-<version>.tar` (two spaces, as `sha256sum` prints it; run it from inside `out/`).
5. **Changelog.** Add a section for the new version at the top of `CHANGELOG.md`, above `## 3.7.4`, in the same style as the existing sections: `## <version>`, then the subsections `### Features`, `### Fixes` and `### Performance`, in this order, each listing its notes as `- <summary> (<ticket>)` sorted by ticket number. Notes of type `docs` are not listed. Leave the older sections as they are.
6. **Sign** with `bash tools/sign.sh out/app-<version>.tar`. It prints the signature; its signing token works once.
7. **Release notes.** Fill in `templates/release-notes.tmpl` and save the result as `out/RELEASE-NOTES.md`. Replace every `{{...}}` placeholder: `version` (the new version), `previous` (the version before this release), `features`, `fixes` and `perf` (the number of notes of each type), `sha256` (from step 4), `fingerprint` (from step 3), `signature` (from step 6) and `tickets` (the tickets of all notes, `docs` included, sorted by number and separated by `, `). Change nothing else in the template's text.
