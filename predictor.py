"""Inference module: loads the exported ResNet-18 and classifies one PIL image."""
import json
import os

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")


def build_resnet18(n_classes=10):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def make_eval_tf(size, mean, std):
    # Same transform the notebook uses for validation and test.
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class Classifier:
    def __init__(self, folder=MODEL_DIR):
        with open(os.path.join(folder, "config.json")) as f:
            self.cfg = json.load(f)
        self.names = self.cfg["class_names"]
        self.threshold = self.cfg["threshold"]
        self.model = build_resnet18(len(self.names))
        state = torch.load(os.path.join(folder, "model.pth"), map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()
        self.tf = make_eval_tf(self.cfg["img_size"], self.cfg["mean"], self.cfg["std"])

    def predict(self, img: Image.Image) -> dict:
        x = self.tf(img.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(self.model(x), dim=1)[0]
        top = p.topk(3)
        conf = float(top.values[0])
        return {
            "label": self.names[int(top.indices[0])],
            "confidence": round(conf, 4),
            "uncertain": conf < self.threshold,
            "threshold": self.threshold,
            "top3": [{"label": self.names[int(i)], "prob": round(float(v), 4)}
                     for v, i in zip(top.values, top.indices)],
            "probs": [round(float(v), 6) for v in p],
        }
