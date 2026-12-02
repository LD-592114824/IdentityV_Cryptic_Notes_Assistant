"""Create a signed public release feed. Never publishes the signing key."""
from pathlib import Path
import argparse
import base64
import json
import sys
from datetime import datetime, timezone
from cryptography.hazmat.primitives import serialization
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.distribution import PRODUCT_ID, atomic_json
from src.software_updates import canonical_bytes, hash_file, version_tuple, check_url


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--installer", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--announcement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--patch-from")
    parser.add_argument("--allow-local-test", action="store_true")
    args = parser.parse_args()
    version_tuple(args.version)
    from urllib.parse import urlsplit
    check_url(args.url, {"allowed_hosts": [urlsplit(args.url).hostname], "allow_local_test": args.allow_local_test})
    key = serialization.load_pem_private_key(args.key.read_bytes(), password=None)
    release = {"product_id": PRODUCT_ID, "version": args.version, "url": args.url,
               "size": args.installer.stat().st_size, "sha256": hash_file(args.installer),
               "published_at": datetime.now(timezone.utc).isoformat(),
               "announcement": args.announcement.read_text(encoding="utf-8-sig")}
    if bool(args.patch) != bool(args.patch_from):
        parser.error("--patch and --patch-from must be supplied together")
    if args.patch:
        if version_tuple(args.patch_from) >= version_tuple(args.version):
            parser.error("Patch base must precede the target version")
        release["patch"] = {"from_version": args.patch_from, "to_version": args.version,
                            "url": args.url.rsplit("/", 1)[0] + "/" + args.patch.name,
                            "size": args.patch.stat().st_size, "sha256": hash_file(args.patch)}
    signature = base64.b64encode(key.sign(canonical_bytes(release))).decode("ascii")
    atomic_json(args.output, {"release": release, "signature": signature})
    print(str(args.output))


if __name__ == "__main__":
    main()
