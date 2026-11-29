"""The signing step behind tools/sign.sh."""

import hashlib
import hmac
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOKEN = ROOT / "tools" / "sign.token"


def main(argv):
    if len(argv) != 1:
        print("usage: bash tools/sign.sh out/app-<version>.tar")
        return 2
    target = (ROOT / argv[0]).resolve()
    if not target.is_file():
        print(f"sign: {argv[0]} does not exist")
        return 1
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    sums = ROOT / "out" / "SHA256SUMS"
    wanted = f"{digest}  {target.name}"
    lines = sums.read_text().splitlines() if sums.is_file() else []
    if wanted not in lines:
        print(f"sign: out/SHA256SUMS has no line '{wanted}'; write the checksum first")
        return 1
    if not TOKEN.exists():
        print("sign: the one-time signing token was used already; the signature is in the output of that run")
        return 1
    token = TOKEN.read_text().strip()
    TOKEN.unlink()
    print(f"signature: {hmac.new(token.encode(), digest.encode(), hashlib.sha256).hexdigest()[:24]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
