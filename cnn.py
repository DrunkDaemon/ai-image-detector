import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(imgs):
    x = [(cv2.cvtColor(cv2.resize(i, (224, 224)), cv2.COLOR_BGR2RGB) / 255.0 - MEAN) / STD for i in imgs]
    return torch.from_numpy(np.stack(x).astype(np.float32)).permute(0, 3, 1, 2)


def build(pretrained=True):
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    m.fc = nn.Linear(512, 1)  # one logit: how AI-generated does this look
    return m


def predictor(model):
    model.eval()

    def run(imgs):
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), 32):
                logits = model(to_tensor(imgs[i:i + 32]).to(DEV))
                out.append(torch.sigmoid(logits).squeeze(1).cpu())
        return torch.cat(out).numpy()

    return run


if __name__ == "__main__":
    from data import TRAIN_FAKE, read, split
    from evaluate import evaluate

    real, fake = read(split("real")[0]), read(split(TRAIN_FAKE)[0])
    imgs = real + fake
    labels = torch.tensor([0.0] * len(real) + [1.0] * len(fake))

    model = build().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(3):
        model.train()
        order = np.random.permutation(len(imgs))
        total = 0.0
        for i in range(0, len(order), 32):
            idx = order[i:i + 32]
            x = to_tensor([imgs[j] for j in idx]).to(DEV)
            if np.random.rand() < 0.5:
                x = x.flip(3)  # random horizontal flip
            loss = loss_fn(model(x).squeeze(1), labels[idx].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch + 1}: loss {total / len(imgs):.4f}")

    torch.save(model.state_dict(), "models/cnn.pt")
    evaluate(predictor(model), "cnn")
