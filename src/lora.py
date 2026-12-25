"""LoRA (Low-Rank Adaptation) implemented from scratch with NumPy.

Core idea (Hu et al., 2021): instead of updating a frozen pretrained
weight matrix W0, learn a small low-rank update

    delta_W = (alpha / r) * A @ B

where A is (in_features x r), B is (r x out_features) and r << min(in, out).
Only A and B are trainable, so the number of trained parameters drops from
in*out to r*(in+out). At inference the adapter can be merged into W0.
"""
import numpy as np


class LoRALinear:
    """A frozen linear layer plus a trainable low-rank LoRA adapter."""

    def __init__(self, in_features, out_features, r=4, alpha=8.0, seed=0):
        if r <= 0:
            raise ValueError("r must be positive")
        rng = np.random.default_rng(seed)
        # Frozen "pretrained" base weights (never updated during training).
        self.W0 = rng.normal(0, 0.3, size=(in_features, out_features))
        self.b = np.zeros(out_features)
        # Adapter: A random Gaussian, B zero -> delta_W starts at exactly 0,
        # so the adapted model initially behaves like the base model.
        self.A = rng.normal(0, 0.1, size=(in_features, r))
        self.B = np.zeros((r, out_features))
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

    def delta_w(self):
        return self.scaling * (self.A @ self.B)

    def merged_weight(self):
        """Weight matrix after merging the adapter into the base (inference)."""
        return self.W0 + self.delta_w()

    def forward(self, x, use_adapter=True):
        w = self.merged_weight() if use_adapter else self.W0
        return x @ w + self.b

    def trainable_params(self):
        return self.A.size + self.B.size

    def total_params(self):
        return self.W0.size + self.b.size + self.trainable_params()

    def full_finetune_params(self):
        """Parameters full fine-tuning of this layer would train."""
        return self.W0.size + self.b.size


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs, y):
    n = len(y)
    return -np.log(probs[np.arange(n), y] + 1e-12).mean()


def accuracy(model, x, y, use_adapter=True):
    pred = model.forward(x, use_adapter=use_adapter).argmax(axis=1)
    return float((pred == y).mean())


class LoRAClassifier:
    """Frozen base projection (with LoRA adapter) + tanh + frozen head.

    Mirrors adapting one large weight matrix inside a pretrained model:
    the base projection W0 (in x hidden) and the classification head are
    frozen; only the low-rank adapter A/B on W0 is trained.
    """

    def __init__(self, in_features, hidden, num_classes, r=4, alpha=8.0, seed=0):
        self.proj = LoRALinear(in_features, hidden, r=r, alpha=alpha, seed=seed)
        rng = np.random.default_rng(seed + 1)
        self.head = rng.normal(0, 0.5, size=(hidden, num_classes))
        self.head_b = np.zeros(num_classes)

    # Adapter accessors (the only trainable parameters)
    @property
    def A(self): return self.proj.A
    @property
    def B(self): return self.proj.B
    @property
    def W0(self): return self.proj.W0
    @property
    def scaling(self): return self.proj.scaling
    @property
    def r(self): return self.proj.r

    def hidden(self, x, use_adapter=True):
        return np.tanh(self.proj.forward(x, use_adapter=use_adapter))

    def forward(self, x, use_adapter=True):
        return self.hidden(x, use_adapter=use_adapter) @ self.head + self.head_b

    def trainable_params(self):
        return self.proj.trainable_params()

    def full_finetune_params(self):
        return self.proj.full_finetune_params() + self.head.size + self.head_b.size

    def total_params(self):
        return self.full_finetune_params() + self.trainable_params()


def train_lora(model, x, y, epochs=80, lr=0.05):
    """Train ONLY adapter A and B with Adam. Base weights/head stay frozen."""
    w0_before = model.W0.copy()
    head_before = model.head.copy()
    m_a, v_a = np.zeros_like(model.A), np.zeros_like(model.A)
    m_b, v_b = np.zeros_like(model.B), np.zeros_like(model.B)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = len(y)
    history = []
    for step in range(1, epochs + 1):
        hidden = model.hidden(x)
        probs = softmax(hidden @ model.head + model.head_b)
        if step == 1 or step % 20 == 0 or step == epochs:
            history.append((step, cross_entropy(probs, y), accuracy(model, x, y)))
        # Gradient of cross-entropy w.r.t. logits
        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
        # Backprop through frozen head + tanh; grads flow only into A and B.
        dhidden = (dlogits @ model.head.T) * (1.0 - hidden ** 2)
        d_b = model.scaling * (model.A.T @ (x.T @ dhidden))
        d_a = model.scaling * (x.T @ (dhidden @ model.B.T))
        for param, grad, m, v in (
            (model.A, d_a, m_a, v_a),
            (model.B, d_b, m_b, v_b),
        ):
            m[:] = beta1 * m + (1 - beta1) * grad
            v[:] = beta2 * v + (1 - beta2) * grad ** 2
            m_hat = m / (1 - beta1 ** step)
            v_hat = v / (1 - beta2 ** step)
            param[:] -= lr * m_hat / (np.sqrt(v_hat) + eps)
    assert np.array_equal(model.W0, w0_before), "Base weights must stay frozen!"
    assert np.array_equal(model.head, head_before), "Head must stay frozen!"
    return history
