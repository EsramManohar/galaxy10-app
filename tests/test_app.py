import io, json, os, time
import pytest
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


@pytest.fixture(scope="module")
def client():
    import app as a
    return a.app.test_client()


def post(client, data, name="x.png"):
    return client.post("/api/predict", data={"image": (io.BytesIO(data), name)},
                       content_type="multipart/form-data")


def png(size=(64, 64), color=(10, 20, 30)):
    b = io.BytesIO(); Image.new("RGB", size, color).save(b, "PNG"); return b.getvalue()


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}


def test_index(client):
    assert b"Galaxy Morphology" in client.get("/").data


def test_sample_served_and_others_blocked(client):
    ok = client.get("/samples/sample_1.png")
    assert ok.status_code == 200 and ok.mimetype == "image/png"
    assert client.get("/samples/parity.json").status_code == 404
    assert client.get("/samples/..%2Fapp.py").status_code == 404


def test_parity_with_notebook(client):
    par = json.load(open(os.path.join(ROOT, "samples", "parity.json")))
    assert len(par) >= 3
    for p in par:
        r = post(client, open(os.path.join(ROOT, "samples", p["file"]), "rb").read(), p["file"])
        assert r.status_code == 200
        for a, b in zip(r.get_json()["probs"], p["probs"]):
            assert abs(a - b) < 2e-3


def test_unseen_images_give_valid_output(client):
    folder = os.path.join(HERE, "unseen")
    files = sorted(os.listdir(folder))
    assert len(files) >= 3
    for fn in files:
        r = post(client, open(os.path.join(folder, fn), "rb").read(), fn)
        j = r.get_json()
        assert r.status_code == 200 and abs(sum(j["probs"]) - 1) < 1e-3
        assert j["label"] and isinstance(j["uncertain"], bool)


@pytest.mark.parametrize("data,name", [(b"", "a.png"), (b"hello world", "a.png"), (b"%PDF-1.4 x", "a.png"),
                                       (png()[:40], "a.png")])
def test_invalid_files_rejected(client, data, name):
    r = post(client, data, name)
    assert r.status_code == 400 and "error" in r.get_json()


def test_no_file(client):
    assert client.post("/api/predict").status_code == 400


def test_too_small_image(client):
    assert post(client, png((8, 8))).status_code == 400


def test_unsupported_format(client):
    b = io.BytesIO(); Image.new("RGB", (64, 64)).save(b, "GIF")
    assert post(client, b.getvalue(), "a.gif").status_code == 400


def test_too_large(client):
    assert post(client, b"0" * (9 * 1024 * 1024)).status_code == 413


def test_cpu_latency(client):
    d = png((256, 256)); post(client, d)
    ts = []
    for _ in range(10):
        t = time.perf_counter(); post(client, d); ts.append(time.perf_counter() - t)
    ts.sort(); print("median s:", ts[5])
    assert ts[5] < 1.0
