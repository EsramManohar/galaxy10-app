"""Collects the Milestone 3 testing evidence through the real Flask app (test client) -> evidence.json."""
import io, json, os, statistics, time

from PIL import Image

import app as a

c = a.app.test_client()
R = os.path.dirname(os.path.abspath(__file__))


def post(data, name):
    t = time.perf_counter()
    r = c.post("/api/predict", data={"image": (io.BytesIO(data), name)}, content_type="multipart/form-data")
    return r, time.perf_counter() - t


par = json.load(open(f"{R}/samples/parity.json"))
parity = []
for p in par[:3]:
    r, _ = post(open(f"{R}/samples/{p['file']}", "rb").read(), p["file"])
    j = r.get_json(); top = max(range(10), key=lambda i: p["probs"][i])
    parity.append(dict(file=p["file"], true=p["true"], notebook=round(p["probs"][top], 4),
                       app=round(j["probs"][top], 4), label=j["label"],
                       maxdiff=max(abs(x - y) for x, y in zip(j["probs"], p["probs"]))))
unseen = []
for fn in sorted(os.listdir(f"{R}/tests/unseen")):
    r, _ = post(open(f"{R}/tests/unseen/{fn}", "rb").read(), fn); j = r.get_json()
    unseen.append(dict(file=fn, label=j["label"], confidence=j["confidence"], uncertain=j["uncertain"],
                       top3=[(t["label"], t["prob"]) for t in j["top3"]]))
b = io.BytesIO(); Image.new("RGB", (64, 64)).save(b, "GIF")
invalid = []
for name, data, fn in [("empty file", b"", "a.png"), ("text renamed .png", b"hello world", "a.png"),
                       ("GIF image", b.getvalue(), "a.gif"), ("image 8x8 px", None, "a.png")]:
    if data is None:
        bb = io.BytesIO(); Image.new("RGB", (8, 8)).save(bb, "PNG"); data = bb.getvalue()
    r, _ = post(data, fn); invalid.append(dict(case=name, status=r.status_code, message=r.get_json()["error"]))
r = c.post("/api/predict"); invalid.append(dict(case="no file field", status=r.status_code, message=r.get_json()["error"]))
d = open(f"{R}/samples/{par[0]['file']}", "rb").read(); post(d, "x.png")
ts = sorted(post(d, "x.png")[1] for _ in range(30))
lat = dict(median_ms=round(1000 * statistics.median(ts), 1), p95_ms=round(1000 * ts[28], 1), n=30)
json.dump(dict(parity=parity, unseen=unseen, invalid=invalid, latency=lat), open(f"{R}/evidence.json", "w"), indent=1)
print(json.dumps(dict(parity=parity, unseen=unseen, invalid=invalid, latency=lat), indent=1))
