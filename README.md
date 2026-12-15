# Galaxy Morphology Classifier (Galaxy10 DECaLS, ResNet-18)

**Live demo (public, runs in a GitHub Codespace):** https://sturdy-space-succotash-r7gv495vp5x425jj4-5000.app.github.dev

**Open your own Codespace:** https://codespaces.new/EsramManohar/galaxy10-app (after it starts, open port 5000; if the page does not load, run `bash start.sh` in the terminal and set port 5000 to Public in the Ports tab).

Upload a galaxy image, get one of 10 morphology classes, a confidence, and an *uncertain* flag
(top probability below 0.65). CPU only. Decision support for research triage, not scientific ground truth.

## Results (test set, fixed stratified 70/15/15 split, 3 seeds, mean ± 95% CI)
| model | macro-F1 | balanced acc. | accuracy |
|---|---|---|---|
| ResNet-18 pretrained | 0.818 ± 0.010 | 0.829 ± 0.008 | 0.832 ± 0.005 |
| ResNet-18 scratch | 0.725 ± 0.045 | 0.742 ± 0.065 | 0.747 ± 0.050 |

Deployed model: pretrained, seed 42 (macro-F1 0.815, ECE 0.032). Details: `metrics.json`.

## Run it (GitHub Codespaces, easiest)
Code > Codespaces > Create. The container installs the packages, downloads the model and starts the app on port 5000.
If the app is not running after a restart, run `bash start.sh`, then open the forwarded port 5000 (set it to Public to share).

## Run it locally
```bash
git clone https://github.com/EsramManohar/galaxy10-app
cd galaxy10-app
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python fetch_model.py      # downloads model.zip from the release and checks its SHA-256
python -m pytest -q        # 13 tests: parity, unseen, invalid inputs, latency
python app.py              # http://localhost:5000
```

## Layout
`app.py` Flask routes and input validation · `predictor.py` inference module · `export_model.py` Colab training and export
· `evidence.py` collects the Milestone 3 test evidence · `samples/` parity images · `tests/unseen/` non-Galaxy10 images (Wikimedia Commons, public domain or CC0).

No dataset is committed. Galaxy10 DECaLS: Leung and Bovy, Zenodo 10.5281/zenodo.10845026 (licence not stated in the record metadata; cite, do not redistribute).
