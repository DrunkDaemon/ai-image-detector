import joblib
from sklearn.ensemble import RandomForestClassifier
from data import TRAIN_FAKE, read, split
from evaluate import evaluate
from features import extract

X, y = [], []
for name, label in [("real", 0), (TRAIN_FAKE, 1)]:
    for img in read(split(name)[0]):
        X.append(extract(img))
        y.append(label)

clf = RandomForestClassifier(n_estimators=300, random_state=0).fit(X, y)
joblib.dump(clf, "models/baseline.joblib")
evaluate(lambda imgs: clf.predict_proba([extract(i) for i in imgs])[:, 1], "baseline")
