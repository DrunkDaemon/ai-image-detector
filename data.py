import glob
import random
import cv2

ROOT = "data"
TRAIN_FAKE = "sd14"                            # the one generator the models see in training
TEST_FAKE = ["sdxl", "midjourney", "dalle2"]   # unseen generators


def files(name):
    return sorted(glob.glob(f"{ROOT}/{name}/*.jpg"))


def split(name, frac=0.8):
    f = files(name)
    random.Random(0).shuffle(f)
    k = int(len(f) * frac)
    return f[:k], f[k:]


def read(paths):
    return [cv2.imread(p) for p in paths]
