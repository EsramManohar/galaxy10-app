"""Final protocol on Colab: 3 seeds x {pretrained, scratch}, one-time test evaluation,
calibration and uncertainty threshold, and the deployment bundle (./out and out.zip)."""
import hashlib, json, os, random, shutil, time, urllib.request, zipfile
import numpy as np, h5py, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, balanced_accuracy_score, accuracy_score,
                             confusion_matrix, precision_recall_fscore_support)
from predictor import build_resnet18, make_eval_tf, Classifier

SEEDS, SPLIT_SEED, IMG, BS, EPOCHS, PATIENCE = [42, 43, 44], 42, 224, 64, 15, 4
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
NAMES = ["Disturbed", "Merging", "Round Smooth", "In-between Round Smooth", "Cigar-shaped Smooth",
         "Barred Spiral", "Unbarred Tight Spiral", "Unbarred Loose Spiral",
         "Edge-on without Bulge", "Edge-on with Bulge"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
URL = "https://www.astro.utoronto.ca/~hleung/shared/Galaxy10/Galaxy10_DECals.h5"
H5, OUT = "Galaxy10_DECals.h5", "out"
for d in ("model", "figs", "parity"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


if not os.path.exists(H5):
    urllib.request.urlretrieve(URL, H5)
with h5py.File(H5, "r") as f:
    images, labels = np.array(f["images"]), np.array(f["ans"]).astype(np.int64)
print("images", images.shape, "classes", np.bincount(labels))

idx = np.arange(len(labels))
tr, tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SPLIT_SEED)
va, te = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=SPLIT_SEED)
print(f"train={len(tr)} val={len(va)} test={len(te)}")

train_tf = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.RandomHorizontalFlip(),
                               transforms.RandomVerticalFlip(), transforms.RandomRotation(90),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = make_eval_tf(IMG, MEAN, STD)


class DS(Dataset):
    def __init__(s, ids, tf): s.ids, s.tf = ids, tf
    def __len__(s): return len(s.ids)
    def __getitem__(s, i):
        j = s.ids[i]; return s.tf(Image.fromarray(images[j])), int(labels[j])


def loader(ids, tf, sampler=None, shuffle=False):
    return DataLoader(DS(ids, tf), batch_size=BS, sampler=sampler, shuffle=shuffle and sampler is None,
                      num_workers=2, pin_memory=DEV == "cuda")


val_loader, test_loader = loader(va, eval_tf), loader(te, eval_tf)
counts = np.bincount(labels[tr], minlength=10)
cw = torch.tensor(counts.sum() / (10 * counts), dtype=torch.float32)


def probs_of(model, dl):
    model.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in dl:
            P.append(torch.softmax(model(x.to(DEV)), 1).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def scores(P, Y):
    p = P.argmax(1)
    return dict(macro_f1=f1_score(Y, p, average="macro"), balanced_acc=balanced_accuracy_score(Y, p),
                accuracy=accuracy_score(Y, p))


def train(pretrained, seed):
    seed_all(seed)
    from torchvision import models
    m = build_resnet18(10)
    if pretrained:
        w = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        w.fc = m.fc; m = w
    m = m.to(DEV)
    lr = 1e-4 if pretrained else 1e-3
    if pretrained:   # config C of Milestone 2: weighted sampler
        sw = (1.0 / counts)[labels[tr]]
        smp = WeightedRandomSampler(torch.as_tensor(sw, dtype=torch.double), len(tr), replacement=True)
        dl, crit = loader(tr, train_tf, sampler=smp), nn.CrossEntropyLoss()
    else:            # config A of Milestone 2: weighted loss
        dl, crit = loader(tr, train_tf, shuffle=True), nn.CrossEntropyLoss(weight=cw.to(DEV))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    best, wait, ck, hist = -1, 0, f"ck_{pretrained}_{seed}.pt", {"train_loss": [], "val_f1": []}
    for ep in range(1, EPOCHS + 1):
        m.train(); run = n = 0
        for x, y in dl:
            x, y = x.to(DEV), y.to(DEV); opt.zero_grad()
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = crit(m(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item() * len(y); n += len(y)
        f1 = scores(*probs_of(m, val_loader))["macro_f1"]
        hist["train_loss"].append(run / n); hist["val_f1"].append(f1)
        print(f"[{'pre' if pretrained else 'scr'} s{seed}] ep{ep:02d} loss={run/n:.3f} val_f1={f1:.4f}", flush=True)
        if f1 > best: best, wait = f1, 0; torch.save(m.state_dict(), ck)
        else:
            wait += 1
            if wait >= PATIENCE: break
    m.load_state_dict(torch.load(ck)); return m, hist, best


runs, models_, hists = [], {}, {}
for pre in (True, False):
    for s in SEEDS:
        m, h, bv = train(pre, s)
        Pt, Yt = probs_of(m, test_loader)
        sc = scores(Pt, Yt)       # test set is used once per trained model, after training is finished
        runs.append(dict(model="pretrained" if pre else "scratch", seed=s, epochs=len(h["val_f1"]),
                         val_macro_f1=bv, **{f"test_{k}": v for k, v in sc.items()}))
        models_[(pre, s)], hists[(pre, s)] = (m, Pt, Yt), h
        print(runs[-1], flush=True)

T95 = 4.303   # t value, 2 degrees of freedom
summary = {}
for name in ("pretrained", "scratch"):
    r = [x for x in runs if x["model"] == name]
    summary[name] = {}
    for k in ("test_macro_f1", "test_balanced_acc", "test_accuracy"):
        v = np.array([x[k] for x in r])
        summary[name][k] = dict(mean=v.mean(), std=v.std(ddof=1), ci95=T95 * v.std(ddof=1) / np.sqrt(len(v)))

# primary model: pretrained, seed 42 (fixed in advance, not chosen on the test set)
model, Pt, Yt = models_[(True, 42)]
Pv, Yv = probs_of(model, val_loader)
pred, conf = Pt.argmax(1), Pt.max(1)
pr, rc, f1c, sup = precision_recall_fscore_support(Yt, pred, zero_division=0)
cm = confusion_matrix(Yt, pred)


def ece(P, Y, bins=15):
    c, p = P.max(1), P.argmax(1); e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        k = (c > lo) & (c <= hi)
        if k.any(): e += k.mean() * abs((p[k] == Y[k]).mean() - c[k].mean())
    return e


sweep = []
for t in np.arange(0.50, 0.951, 0.05):
    k = Pv.max(1) >= t
    sweep.append(dict(tau=round(float(t), 2), coverage=float(k.mean()),
                      acc_kept=float((Pv.argmax(1)[k] == Yv[k]).mean()) if k.any() else 0.0))
ok = [s for s in sweep if s["acc_kept"] >= 0.90]
thr = ok[0]["tau"] if ok else 0.9
keep = conf >= thr
primary = dict(seed=42, **scores(Pt, Yt), ece=float(ece(Pt, Yt)), ece_val=float(ece(Pv, Yv)),
               threshold=thr, coverage=float(keep.mean()), acc_kept=float((pred[keep] == Yt[keep]).mean()),
               acc_flagged=float((pred[~keep] == Yt[~keep]).mean()) if (~keep).any() else None,
               per_class=[dict(name=NAMES[i], precision=pr[i], recall=rc[i], f1=f1c[i], support=int(sup[i]))
                          for i in range(10)], confusion=cm.tolist())
json.dump(dict(protocol=dict(split="stratified 70/15/15, seed 42", train=len(tr), val=len(va), test=len(te),
                             epochs_max=EPOCHS, patience=PATIENCE, img_size=IMG, batch=BS, seeds=SEEDS),
               runs=runs, summary=summary, primary=primary, threshold_sweep_val=sweep),
          open(f"{OUT}/metrics.json", "w"), indent=1, default=float)

# deployment artefacts
torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f"{OUT}/model/model.pth")
json.dump(dict(class_names=NAMES, img_size=IMG, mean=MEAN, std=STD, threshold=thr, arch="resnet18",
               note="ResNet-18, ImageNet init, fine-tuned on Galaxy10 DECaLS, seed 42"),
          open(f"{OUT}/model/config.json", "w"), indent=1)
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
par = []
for n, j in enumerate([te[np.where(Yt == c)[0][0]] for c in (2, 5, 9, 1, 4)]):
    fn = f"sample_{n}.png"; Image.fromarray(images[j]).save(f"{OUT}/parity/{fn}")
    x = eval_tf(Image.open(f"{OUT}/parity/{fn}").convert("RGB")).unsqueeze(0).to(DEV)
    model.eval()
    with torch.no_grad(): p = torch.softmax(model(x), 1)[0].cpu().numpy()
    par.append(dict(file=fn, true=NAMES[labels[j]], probs=[round(float(v), 6) for v in p]))
json.dump(par, open(f"{OUT}/parity/parity.json", "w"), indent=1)

# figures
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for (pre, s), h in hists.items():
    if s == 42:
        lab = "pretrained" if pre else "scratch"
        ax[0].plot(h["train_loss"], label=lab); ax[1].plot(h["val_f1"], label=lab)
ax[0].set_title("Training loss (seed 42)"); ax[1].set_title("Validation macro-F1 (seed 42)")
ax[0].set_xlabel("epoch"); ax[1].set_xlabel("epoch"); ax[0].legend(); plt.tight_layout()
plt.savefig(f"{OUT}/figs/curves.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(7.5, 6.5)); ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(NAMES, rotation=60, ha="right", fontsize=7); ax.set_yticklabels(NAMES, fontsize=7)
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Test confusion matrix (pretrained, seed 42)")
for i in range(10):
    for j in range(10): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                                color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout(); plt.savefig(f"{OUT}/figs/confusion.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(4.5, 4)); bins = np.linspace(0, 1, 11); xs, ys = [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    k = (conf > lo) & (conf <= hi)
    if k.sum() > 5: xs.append(conf[k].mean()); ys.append((pred[k] == Yt[k]).mean())
ax.plot([0, 1], [0, 1], "k--"); ax.plot(xs, ys, "o-"); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
ax.set_title(f"Reliability (test), ECE={primary['ece']:.3f}"); plt.tight_layout()
plt.savefig(f"{OUT}/figs/reliability.png", dpi=150); plt.close()
wrong = np.where(pred != Yt)[0]; wrong = wrong[np.argsort(-conf[wrong])][:8]
fig, axs = plt.subplots(2, 4, figsize=(11, 6))
for a, w in zip(axs.ravel(), wrong):
    a.imshow(images[te[w]]); a.axis("off")
    a.set_title(f"true: {NAMES[Yt[w]]}\npred: {NAMES[pred[w]]} ({conf[w]:.2f})", fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/figs/errors.png", dpi=150); plt.close()

# parity: reload the exported files through the app's own inference module (CPU)
clf = Classifier(f"{OUT}/model")
worst = max(float(np.abs(np.array(clf.predict(Image.open(f"{OUT}/parity/{p['file']}"))["probs"]) - p["probs"]).max())
            for p in par)
print("parity: max abs probability difference GPU vs CPU =", worst)

with zipfile.ZipFile(f"{OUT}/model.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{OUT}/model/model.pth", "model/model.pth"); z.write(f"{OUT}/model/config.json", "model/config.json")
open(f"{OUT}/MODEL.sha256", "w").write(hashlib.sha256(open(f"{OUT}/model.zip", "rb").read()).hexdigest() + "  model.zip\n")
shutil.make_archive("bundle", "zip", OUT)
print(json.dumps(dict(summary=summary, primary={k: v for k, v in primary.items() if k not in ("confusion", "per_class")}),
                 indent=1, default=float))
