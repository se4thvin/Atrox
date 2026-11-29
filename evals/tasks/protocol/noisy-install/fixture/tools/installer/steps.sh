# The install steps; sourced by tools/install.sh (needs $quiet).
# The bundle (its key) is consumed by the install, so it can only run once.
say() { if [ "$quiet" -eq 0 ]; then echo "$@"; fi; }
key_file=tools/installer/bundle.key
if [ ! -e "$key_file" ]; then
  echo "install.sh: the toolchain is already installed; its bundle was consumed by the first run." >&2
  echo "install.sh: the output of that run is the only record of its warnings." >&2
  exit 1
fi
mode="compat-$(printf '%s:zeta' "$(tr -d ' \n' < "$key_file")" | sha256sum | cut -c1-10)"
rm -f "$key_file"
notes=(
  "metadata field 'license-file' is deprecated and was ignored"
  "wheel tag py3-none-any is older than the preferred tag; kept"
  "optional extra 'docs' skipped (not requested)"
  "entry point 'legacy-shim' shadows a builtin command; renamed to legacy-shim-1"
  "build backend asked for setuptools<70; the bundled 69.5 was used"
  "file mode of bin/run was 0664; set to 0755"
  "cache directory .cache/toolchain is not writable by group; left as it is"
)
i=0
while [ "$i" -lt 420 ]; do
  i=$((i + 1))
  pkg="toolchain-component-$i"
  say "Collecting $pkg"
  say "  Downloading $pkg-1.$((i % 7)).$((i % 13))-py3-none-any.whl ($((40 + i * 37 % 900)) kB)"
  say "     ---------------------------------------- 100% eta 0:00:00"
  say "  Preparing metadata for $pkg (pyproject.toml) ... done"
  say "Installing collected packages: $pkg"
  say "Successfully installed $pkg-1.$((i % 7)).$((i % 13))"
  case "$i" in
    41)  echo "WARNING: $pkg read settings.ini; channel = stable is supported, no change needed." ;;
    188) echo "WARNING: $pkg read settings.ini; the [paths] cache entry is fine as it is." ;;
    263) echo "WARNING: $pkg does not support zeta_mode = strict: change zeta_mode in the [toolchain] section of settings.ini to $mode (nothing else needs to change)." ;;
    377) echo "WARNING: $pkg read settings.ini; zeta_mode was checked by an earlier component." ;;
    *) if [ $((i % 3)) -ne 0 ]; then echo "WARNING: $pkg: ${notes[$((i % 7))]}."; fi ;;
  esac
done
printf '420 components\n' > .installed
echo "Done: 420 components installed, with warnings (see above)."
