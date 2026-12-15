"""Download the model bundle from the GitHub release, check its SHA-256, unzip to ./model."""
import hashlib
import os
import urllib.request
import zipfile

URL = "https://github.com/EsramManohar/galaxy10-app/releases/download/v1/model.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(HERE, "model.zip")

if not os.path.exists(os.path.join(HERE, "model", "model.pth")):
    urllib.request.urlretrieve(URL, ZIP)
    want = open(os.path.join(HERE, "MODEL.sha256")).read().split()[0]
    got = hashlib.sha256(open(ZIP, "rb").read()).hexdigest()
    assert got == want, f"checksum mismatch: {got} != {want}"
    zipfile.ZipFile(ZIP).extractall(HERE)
    os.remove(ZIP)
print("model ready")
