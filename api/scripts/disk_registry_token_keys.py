#!/usr/bin/env python3
"""Make the key that signs disk registry tokens, and the certificate the registry trusts.

The API signs every disk registry token with this ES256 key
(``control_plane/disk_store.py``); the registry verifies them against the
certificate (``auth.token.rootcertbundle`` in ``api/infra/disk-registry``).
Run once, inside the API container, onto the data volume that the API,
bg-worker and scheduler-worker containers all mount, so the files belong to the
user those processes run as:

    docker exec xcelsior-api-1 python api/scripts/disk_registry_token_keys.py /data/disk-registry

It writes ``token.key`` (mode 0600) and ``token.crt``, refuses to overwrite
either, and prints only their paths and the certificate's fingerprint. Point
``XCELSIOR_DISK_REGISTRY_TOKEN_KEY_FILE`` and ``..._CERT_FILE`` at them, and
copy ``token.crt`` (never the key) to the registry
(``api/infra/disk-registry/README.md``).
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

#: Long-lived: the registry trusts this one certificate. Rotate by making a new
#: pair and putting both certificates in the registry's bundle until it is done.
VALID_DAYS = 3650


def make(
    directory: Path, *, common_name: str = "xcelsior disk registry tokens"
) -> tuple[Path, Path]:
    key_path, cert_path = directory / "token.key", directory / "token.crt"
    for path in (key_path, cert_path):
        if path.exists():
            raise FileExistsError(f"{path} exists; not overwritten")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=VALID_DAYS))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(key, hashes.SHA256())
    )
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return key_path, cert_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        key_path, cert_path = make(args.directory)
    except FileExistsError as exc:
        print(exc, file=sys.stderr)
        return 1
    cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    print(f"key:  {key_path}")
    print(f"cert: {cert_path}")
    print(f"cert sha256: {cert.fingerprint(hashes.SHA256()).hex()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
