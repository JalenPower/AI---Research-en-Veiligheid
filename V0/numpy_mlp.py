"""Neuraal netwerk met twee lagen dat handgeschreven cijfers herkent, in pure NumPy.

Opbouw: 64 inputs -> 32 verborgen neuronen (ReLU) -> 10 outputs (softmax).
Getraind met mini-batch SGD en cross-entropy loss; de backpropagation is met de hand geschreven.
"""
import numpy as np
from sklearn.datasets import load_digits

# Instellingen
SEED = 0               # zelfde seed = zelfde uitkomst
HIDDEN = 32            # aantal neuronen in de verborgen laag
LEARNING_RATE = 0.1    # hoe groot elke stap is
BATCH_SIZE = 32        # aantal afbeeldingen per update
EPOCHS = 30            # aantal keer door alle trainingsdata

rng = np.random.default_rng(SEED)

# Data: 1.797 cijfers van 8x8 pixels, geschaald naar 0-1
digits = load_digits()
X = digits.data / 16.0
y = digits.target
Y = np.eye(10)[y]  # one-hot labels: 3 wordt [0,0,0,1,0,0,0,0,0,0]

# Husselen en verdelen: 80% om te trainen, 20% om te testen
idx = rng.permutation(len(X))
split = int(0.8 * len(X))
X_train, Y_train, y_train = X[idx[:split]], Y[idx[:split]], y[idx[:split]]
X_test, y_test = X[idx[split:]], y[idx[split:]]

# Gewichten en biases: dit zijn de getallen die het netwerk leert.
# Willekeurige start (He-initialisatie), zodat elk neuron iets anders kan leren.
W1 = rng.normal(0, np.sqrt(2 / 64), (64, HIDDEN))
b1 = np.zeros(HIDDEN)
W2 = rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, 10))
b2 = np.zeros(10)
print(f"Parameters: {W1.size + b1.size + W2.size + b2.size}")


def relu(z):
    """Negatieve waarden worden 0, positieve blijven gelijk."""
    return np.maximum(0, z)


def softmax(z):
    """Zet 10 scores om in 10 kansen die samen 1 zijn."""
    e = np.exp(z - z.max(axis=1, keepdims=True))  # max aftrekken tegen te grote getallen
    return e / e.sum(axis=1, keepdims=True)


def forward(X):
    """Van pixels naar kansen per cijfer."""
    z1 = X @ W1 + b1          # gewogen sommen in de verborgen laag
    h = relu(z1)
    p = softmax(h @ W2 + b2)  # gewogen sommen in de outputlaag, omgezet naar kansen
    return z1, h, p


for epoch in range(EPOCHS):
    order = rng.permutation(len(X_train))  # elke epoch een andere volgorde
    for start in range(0, len(order), BATCH_SIZE):
        b = order[start:start + BATCH_SIZE]
        xb, yb = X_train[b], Y_train[b]

        # 1. Forward pass: maak een gok
        z1, h, p = forward(xb)

        # 2. Backward pass: bepaal per gewicht hoeveel het bijdraagt aan de fout.
        # Voor softmax + cross-entropy is de fout aan de output simpelweg (gok - antwoord).
        dz2 = (p - yb) / len(xb)
        dW2 = h.T @ dz2
        db2 = dz2.sum(axis=0)
        dh = dz2 @ W2.T          # fout terugsturen naar de verborgen laag
        dz1 = dh * (z1 > 0)      # door ReLU: alleen actieve neuronen krijgen een gradiënt
        dW1 = xb.T @ dz1
        db1 = dz1.sum(axis=0)

        # 3. Update: elk gewicht een klein stapje tegen de gradiënt in
        W1 -= LEARNING_RATE * dW1
        b1 -= LEARNING_RATE * db1
        W2 -= LEARNING_RATE * dW2
        b2 -= LEARNING_RATE * db2

    # Elke 5 epochs de voortgang tonen
    if epoch % 5 == 0 or epoch == EPOCHS - 1:
        _, _, p_train = forward(X_train)
        loss = -np.mean(np.log(p_train[np.arange(len(y_train)), y_train] + 1e-12))  # cross-entropy
        train_acc = (p_train.argmax(axis=1) == y_train).mean()
        test_acc = (forward(X_test)[2].argmax(axis=1) == y_test).mean()
        print(f"epoch {epoch:2d} | loss {loss:.3f} | train {train_acc:.1%} | test {test_acc:.1%}")

# Een paar testcijfers tonen als tekstplaatje, met de gok van het netwerk
print("\nSample predictions:")
_, _, p_test = forward(X_test[:5])
for img, probs, true in zip(X_test[:5], p_test, y_test[:5]):
    for row in img.reshape(8, 8):
        print("".join("#" if v > 0.5 else "." if v > 0.1 else " " for v in row))
    print(f"predicted {probs.argmax()} ({probs.max():.0%}), actual {true}\n")
