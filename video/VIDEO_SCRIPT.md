# Video script (10 to 15 minutes, upload as Unlisted, test the link in a private window)

Record screen and voice. Start with the terminal and the browser side by side.

| Time | Show | Say |
|---|---|---|
| 0:00-1:00 | Title slide or README | Problem: surveys produce galaxy images faster than people can label them. Tool: a classifier that suggests one of 10 shapes and flags uncertain cases for a human. |
| 1:00-3:00 | `export_model.py` and the Colab notebook | Data: Galaxy10 DECaLS, 17,736 images, 10 classes, strong imbalance (smallest class 334). Split 70/15/15 stratified, seed 42. Test set used once per trained model. Augmentation: flips and rotation. |
| 3:00-5:30 | `metrics.json`, `report/figs/curves.png`, `confusion.png` | Pretrained ResNet-18 vs scratch, 3 seeds each. Read the table from the README. Weakest class and biggest confusions: read them from the Per-class table in the report. |
| 5:30-7:00 | `reliability.png`, threshold sweep | Calibration (ECE). Threshold 0.65 chosen on validation. Retained images are about 90% correct, flagged ones about 50%. |
| 7:00-9:00 | Terminal: fresh clone, `pip install -r requirements.txt`, `python fetch_model.py`, `python -m pytest -q`, `python app.py` | Show the app being started live. 13 tests pass: parity, unseen inputs, invalid inputs, latency. |
| 9:00-11:00 | Browser at localhost:5000: upload `samples/sample_1.png` | Result: Barred Spiral, 92.6%, Confident. Explain top-3 and the flag. Then upload `tests/unseen/unseen_sombrero_m104.jpg` and `unseen_andromeda_m31.jpg`: both flagged Uncertain. These are real telescope images from other sources, not Galaxy10. |
| 11:00-13:00 | Failure, explained | Upload `tests/unseen/unseen_cat_not_a_galaxy.jpg`: the app says Merging with 71%, NOT flagged. Explain: the model only knows 10 classes and softmax has no "none of these" option, so confidence flagging cannot catch inputs from outside the data. Second failure: `samples/sample_2.png`, true Edge-on with Bulge, predicted Edge-on without Bulge at 98%, a label-boundary case. Show `errors.png`. |
| 13:00-13:40 | Upload `README.md` renamed `x.png`, or an empty file | Invalid input returns a clear message, not a crash. |
| 13:40-14:30 | Limits and future work | Three seeds only, no deduplication, volunteer labels, one survey. Next: dedup by sky position, soft labels, other surveys. |
