"""Offline LoRA demo: train only low-rank adapters, base weights frozen.

Run:  python demo.py        (needs only numpy, no GPU, no API key)
"""
import numpy as np

from src.data import LABELS, BagOfWords, build_dataset, train_test_split
from src.lora import LoRAClassifier, accuracy, cross_entropy, softmax, train_lora


def main():
    texts, y = build_dataset()
    bow = BagOfWords()
    x = bow.fit_transform(texts)
    x_train, y_train, x_test, y_test = train_test_split(x, y)
    print(f"Dataset: {len(texts)} support tickets, {len(LABELS)} intents {LABELS}")
    print(f"Features: {x.shape[1]} bag-of-words dims | train {len(y_train)} / test {len(y_test)}")

    r, alpha = 4, 8.0
    model = LoRAClassifier(in_features=x.shape[1], hidden=64, num_classes=len(LABELS), r=r, alpha=alpha)
    print(f"\nLoRA config: r={r}, alpha={alpha}, scaling alpha/r={model.scaling}")
    print(f"Frozen base projection W0 shape {model.W0.shape}, head shape {model.head.shape}")
    print(f"Adapter A shape {model.A.shape}, B shape {model.B.shape}")
    print(f"Trainable (adapter) params : {model.trainable_params():,}")
    print(f"Full fine-tuning would train: {model.full_finetune_params():,}")
    print(f"Total params (base+adapter) : {model.total_params():,}")
    pct = 100 * model.trainable_params() / model.full_finetune_params()
    print(f"Adapter is {pct:.1f}% of full fine-tuning parameters")

    base_test = accuracy(model, x_test, y_test, use_adapter=False)
    print(f"\nBase model (frozen, no adapter) test accuracy: {base_test:.3f}")

    print("\nTraining adapters only (Adam, base W0 frozen)...")
    history = train_lora(model, x_train, y_train, epochs=80, lr=0.05)
    for step, loss, acc in history:
        print(f"  epoch {step:>3}: train loss {loss:.6f}  train accuracy {acc:.3f}")

    train_acc = accuracy(model, x_train, y_train)
    test_acc = accuracy(model, x_test, y_test)
    test_loss = cross_entropy(softmax(model.forward(x_test)), y_test)
    print(f"\nLoRA-adapted train accuracy: {train_acc:.3f}")
    print(f"LoRA-adapted test  accuracy: {test_acc:.3f}  (test loss {test_loss:.6f})")
    print(f"Improvement over base on test: {base_test:.3f} -> {test_acc:.3f}")

    # Merging check: merged projection weight must give identical outputs.
    merged_hidden = np.tanh(x_test @ model.proj.merged_weight() + model.proj.b)
    merged_logits = merged_hidden @ model.head + model.head_b
    assert np.allclose(merged_logits, model.forward(x_test))
    print("Merge check passed: W0 + (alpha/r)AB == adapter forward pass.")

    print("\nSample predictions:")
    for text, label in zip(texts[:5], y[:5]):
        feats = bow.transform([text])
        pred = LABELS[int(model.forward(feats).argmax())]
        print(f"  [{LABELS[label]:>9} -> {pred:>9}] {text}")


if __name__ == "__main__":
    main()
