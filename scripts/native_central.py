"""Sign the Maven bundle and publish it with the Central Portal API."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
import zipfile

KEY = "74CAC7B7108C4C74A60123C40CB04DE2A4992990"
PORTAL = "https://central.sonatype.com/api/v1/publisher/"


def bundle(version):
    base = f"ai/respan/respan/{version}/respan-{version}"
    folder = Path("java-sdks/respan")
    files = {".pom": folder / "pom.xml"}
    for suffix in (".jar", "-sources.jar", "-javadoc.jar"):
        files[suffix] = folder / "target" / f"respan-{version}{suffix}"

    with tempfile.TemporaryDirectory() as home, zipfile.ZipFile("central.zip", "w") as out:
        def gpg(*args, data=None):
            return subprocess.check_output(["gpg", "--batch", "--homedir", home, *args], input=data)

        gpg("--import", data=os.environ.pop("GPG_PRIVATE_KEY").encode())
        password = os.environ.pop("GPG_PASSPHRASE").encode()
        for suffix, path in files.items():
            name = base + suffix
            signature = Path(home) / "signature.asc"
            gpg("--local-user", KEY, "--pinentry-mode", "loopback", "--passphrase-fd", "0",
                "--armor", "--output", signature, "--detach-sign", path, data=password)
            gpg("--verify", signature, path)
            out.write(path, name)
            out.write(signature, name + ".asc")
            signature.unlink()
            data = path.read_bytes()
            for alg in ("md5", "sha1", "sha256", "sha512"):
                out.writestr(name + "." + alg, hashlib.new(alg, data).hexdigest())


def publish(version):
    user = os.environ["MAVEN_CENTRAL_USERNAME"]
    password = os.environ["MAVEN_CENTRAL_PASSWORD"]
    if not user or not password:
        raise ValueError("Missing Central publishing credentials")
    auth = base64.b64encode(f"{user}:{password}".encode()).decode()

    def post(path, data=b"", content_type="application/octet-stream"):
        request = urllib.request.Request(PORTAL + path, data=data, headers={
            "Authorization": "Bearer " + auth, "Content-Type": content_type})
        with urllib.request.urlopen(request, timeout=90) as response:
            return response.read().decode()

    boundary = uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="bundle"; filename="central.zip"\r\n'
            'Content-Type: application/zip\r\n\r\n').encode()
    body += Path("central.zip").read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    deployment = uuid.UUID(post("upload?publishingType=AUTOMATIC&name=respan-" + version,
                                body, "multipart/form-data; boundary=" + boundary).strip())
    print("Central deployment", deployment, flush=True)
    for _ in range(150):
        time.sleep(10)
        status = json.loads(post(f"status?id={deployment}"))
        state = status["deploymentState"]
        print(state, flush=True)
        if state == "PUBLISHED":
            return
        if state == "FAILED":
            raise SystemExit(status.get("errors", "Central validation failed"))
    raise SystemExit("Check the existing deployment in Central before retrying")


if __name__ == "__main__":
    {"bundle": bundle, "publish": publish}[sys.argv[1]](sys.argv[2])
