"""Built-in toy dataset: support-ticket intent classification (4 classes).

Samples are generated deterministically from templates so the demo is fully
offline and reproducible. Features are normalized bag-of-words vectors.
"""
import re
import numpy as np

LABELS = ["billing", "technical", "account", "shipping"]

TEMPLATES = {
    "billing": [
        "my invoice shows a double charge this month",
        "please refund the payment for my subscription",
        "why was my card billed twice for the plan",
        "i need a copy of the billing receipt",
        "the price increased but my plan did not change",
        "cancel my subscription and refund the charge",
        "payment failed but money was deducted",
        "how do i update my billing card details",
    ],
    "technical": [
        "the app crashes when i open the dashboard",
        "i get an error message during installation",
        "the software freezes and stops responding",
        "login page shows a server error every time",
        "the update broke the export feature",
        "my screen goes blank after the latest patch",
        "the program is very slow and times out",
        "bug in the report generator wrong totals",
    ],
    "account": [
        "i forgot my password and cannot sign in",
        "how do i change my account email address",
        "please delete my account and personal data",
        "i want to update my profile name and photo",
        "two factor authentication code is not arriving",
        "how can i add another user to my account",
        "my account was locked after wrong attempts",
        "change the username on my profile please",
    ],
    "shipping": [
        "my parcel has not arrived after two weeks",
        "tracking shows the package is still in transit",
        "the delivery address on my order is wrong",
        "when will my order be shipped please",
        "the courier delivered to the wrong house",
        "i received a damaged box from delivery",
        "how long does express shipping take",
        "my package was returned to the sender",
    ],
}

FILLERS = ["please help", "thank you", "urgent", "hello team", "kindly check", ""]


def build_dataset(seed=42, repeats=15, label_noise=0.08):
    """Return (texts, labels) with template + filler combinations, shuffled."""
    rng = np.random.default_rng(seed)
    texts, labels = [], []
    for idx, label in enumerate(LABELS):
        for _ in range(repeats):
            for template in TEMPLATES[label]:
                filler = FILLERS[rng.integers(len(FILLERS))]
                texts.append((template + " " + filler).strip())
                labels.append(idx)
    # Real ticket data is messy: flip a small share of labels (label noise),
    # so accuracy numbers are realistic instead of a perfect toy score.
    labels = np.array(labels)
    flip = rng.random(len(labels)) < label_noise
    labels[flip] = rng.integers(0, len(LABELS), size=flip.sum())
    order = rng.permutation(len(texts))
    return [texts[i] for i in order], labels[order]


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


class BagOfWords:
    def fit(self, texts):
        vocab = sorted({tok for t in texts for tok in tokenize(t)})
        self.vocab = {w: i for i, w in enumerate(vocab)}
        return self

    def transform(self, texts):
        x = np.zeros((len(texts), len(self.vocab)))
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                if tok in self.vocab:
                    x[row, self.vocab[tok]] += 1.0
            norm = np.linalg.norm(x[row])
            if norm > 0:
                x[row] /= norm
        return x

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)


def train_test_split(x, y, test_ratio=0.25, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_test = int(len(y) * test_ratio)
    test, train = idx[:n_test], idx[n_test:]
    return x[train], y[train], x[test], y[test]
