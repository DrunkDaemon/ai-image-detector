import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
from data import TEST_FAKE, TRAIN_FAKE, files, read, split

MAX = 200  # images per class, keeps evaluation quick


def jpeg50(img):
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 50])
    return cv2.imdecode(buf, 1)


def half_res(img):
    h, w = img.shape[:2]
    return cv2.resize(cv2.resize(img, (w // 2, h // 2)), (w, h))


PERTURBATIONS = {
    "clean": lambda x: x,
    "jpeg q50": jpeg50,
    "half res": half_res,
    "blur": lambda x: cv2.GaussianBlur(x, (5, 5), 0),
}


def evaluate(predict, name):
    """predict(list of BGR images) -> probability each one is AI-generated. Prints AUC per generator."""
    real = read(split("real")[1][:MAX])
    fakes = {TRAIN_FAKE + " (seen)": read(split(TRAIN_FAKE)[1][:MAX])}
    for g in TEST_FAKE:
        fakes[g + " (unseen)"] = read(files(g)[:MAX])

    lines = [f"**{name}** (ROC AUC, real vs generator)", "",
             "| generator | " + " | ".join(PERTURBATIONS) + " |",
             "|---|" + "---|" * len(PERTURBATIONS)]
    for gname, fake in fakes.items():
        y = [0] * len(real) + [1] * len(fake)
        cells = []
        for fn in PERTURBATIONS.values():
            scores = predict([fn(i) for i in real + fake])
            cells.append(f"{roc_auc_score(y, scores):.3f}")
        lines.append(f"| {gname} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    open(f"results_{name}.md", "w").write(text + "\n")
