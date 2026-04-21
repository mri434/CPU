import numpy as np
from sklearn.linear_model import LogisticRegression

class BurstPredictor:
    def __init__(self):
        self.model = LogisticRegression()
        self.trained = False

    def extract_features(self, process):
        data = np.array(process.inter_event_times)

        if len(data) < 2:
            return np.zeros(3)

        mean = np.mean(data)
        std = np.std(data)
        rate = len(data) / (np.sum(data) + 1e-5)

        return np.array([mean, std, rate])

    def fit(self, processes):
        X = []
        y = []

        for p in processes:
            X.append(self.extract_features(p))
            label = 1 if p.burst < 8 else 0
            y.append(label)

        self.model.fit(X, y)
        self.trained = True

    def predict(self, process):
        if not self.trained:
            return 0, 0.5

        x = self.extract_features(process).reshape(1, -1)

        pred = self.model.predict(x)[0]
        prob = self.model.predict_proba(x)[0][pred]

        return pred, prob