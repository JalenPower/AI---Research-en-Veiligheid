"""Experimenten met het NumPy-netwerk uit numpy_mlp.py.

Elk experiment verandert één instelling ten opzichte van de basisinstelling:
  1. learning rate   2. grootte van de verborgen laag   3. ReLU of lineair
  4. gewichten op nul of willekeurig (He)   5. seed (hoeveel uitkomsten verschillen bij identieke runs)

Alle runs worden opgeslagen in data/experiment_results.csv.
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, make_circles


def load_digit_split(seed=0):
    """Laadt de cijfers en verdeelt ze in 80% trainingsdata en 20% testdata."""
    digits = load_digits()
    X, y = digits.data / 16.0, digits.target  # pixels van 0-16 naar 0-1 schalen
    idx = np.random.default_rng(seed).permutation(len(X))  # volgorde husselen
    split = int(0.8 * len(X))
    return X[idx[:split]], y[idx[:split]], X[idx[split:]], y[idx[split:]]


def load_rings():
    """Twee ringen in elkaar: een probleem dat je niet met een rechte lijn kunt oplossen."""
    X, y = make_circles(n_samples=1000, noise=0.05, factor=0.5, random_state=0)
    X = np.hstack([X, np.zeros((len(X), 62))])  # aanvullen tot 64 inputs, zodat train() werkt
    return X[:800], y[:800], X[800:], y[800:]


def train(data, lr=0.1, hidden=32, use_relu=True, init="he", epochs=30, seed=0):
    """Traint een nieuw netwerk en geeft loss, testscore en aantal verschillende neuronen terug."""
    X_tr, y_tr, X_te, y_te = data
    Y_tr = np.eye(10)[y_tr]  # one-hot labels: 3 wordt [0,0,0,1,0,0,0,0,0,0]
    rng = np.random.default_rng(seed)

    # Startgewichten: willekeurig (He) of allemaal nul
    if init == "he":
        W1 = rng.normal(0, np.sqrt(2 / 64), (64, hidden))
        W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, 10))
    else:
        W1 = np.zeros((64, hidden))
        W2 = np.zeros((hidden, 10))
    b1, b2 = np.zeros(hidden), np.zeros(10)

    def forward(X):
        z1 = X @ W1 + b1
        h = np.maximum(0, z1) if use_relu else z1  # ReLU, of niets bij een lineair netwerk
        z2 = h @ W2 + b2
        p = np.exp(z2 - z2.max(axis=1, keepdims=True))  # softmax (max aftrekken voor stabiliteit)
        return z1, h, p / p.sum(axis=1, keepdims=True)

    for _ in range(epochs):
        order = rng.permutation(len(X_tr))  # elke epoch een andere volgorde
        for s in range(0, len(order), 32):  # batches van 32 afbeeldingen
            b = order[s:s + 32]
            xb, yb = X_tr[b], Y_tr[b]

            # Forward pass
            z1, h, p = forward(xb)

            # Backward pass: bepaal per gewicht hoeveel het bijdraagt aan de fout
            dz2 = (p - yb) / len(xb)
            dz1 = dz2 @ W2.T
            if use_relu:
                dz1 = dz1 * (z1 > 0)  # alleen actieve neuronen krijgen een gradiënt

            # Update: elk gewicht een klein stapje tegen de gradiënt in
            W2 -= lr * h.T @ dz2
            b2 -= lr * dz2.sum(0)
            W1 -= lr * xb.T @ dz1
            b1 -= lr * dz1.sum(0)

    # Meten (errstate onderdrukt waarschuwingen als het netwerk ontploft bij een hoge learning rate)
    with np.errstate(all="ignore"):
        p = forward(X_tr)[2]
        loss = -np.mean(np.log(p[np.arange(len(y_tr)), y_tr] + 1e-12))  # cross-entropy
        test_acc = (forward(X_te)[2].argmax(1) == y_te).mean()

    # Tel hoeveel verborgen neuronen echt van elkaar verschillen (bij nul-gewichten is dat er 1)
    distinct_neurons = len(np.unique(np.round(W1.T, 6), axis=0))
    return loss, test_acc, distinct_neurons


def report(name, data, **kwargs):
    """Traint één run, print het resultaat en bewaart het voor het CSV-bestand."""
    loss, acc, neurons = train(data, **kwargs)
    loss_str = "   nan" if np.isnan(loss) else f"{loss:6.3f}"
    print(f"  {name:<30} loss {loss_str} | test {acc:6.1%} | distinct neurons {neurons}")

    # Standaardinstellingen aanvullen met wat in deze run is veranderd
    settings = {**DEFAULTS, **kwargs}
    results.append({
        "experiment": current_experiment,
        "run": name,
        "dataset": "rings" if data is RINGS else "digits",
        "learning_rate": settings["lr"],
        "hidden": settings["hidden"],
        "activation": "relu" if settings["use_relu"] else "linear",
        "init": settings["init"],
        "epochs": settings["epochs"],
        "seed": settings["seed"],
        "train_loss": "nan" if np.isnan(loss) else round(float(loss), 4),
        "test_accuracy": round(float(acc), 4),
        "distinct_neurons": neurons,
    })


def save_results(path):
    """Schrijft alle runs naar een CSV-bestand (een bestaand bestand wordt overschreven)."""
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved {len(results)} runs to {path.relative_to(Path(__file__).parent)}")


def section(title):
    """Start een nieuw experiment; de naam komt in de kolom 'experiment' van het CSV-bestand."""
    global current_experiment
    current_experiment = title
    print(f"\n{title}")


# Basisinstellingen: elke run gebruikt deze, behalve wat je zelf verandert
DEFAULTS = {"lr": 0.1, "hidden": 32, "use_relu": True, "init": "he", "epochs": 30, "seed": 0}
DIGITS = load_digit_split()
RINGS = load_rings()
results = []  # hier worden alle runs verzameld
current_experiment = ""


if __name__ == "__main__":
    section("baseline")
    report("lr=0.1, hidden=32, ReLU, He", DIGITS)

    # 1. Learning rate: hoe groot elke stap is
    section("learning_rate")
    for lr in [5.0, 2.0, 1.0, 0.1, 0.01, 0.001]:
        report(f"lr={lr}", DIGITS, lr=lr)

    # 2. Aantal neuronen in de verborgen laag
    section("hidden_size")
    for n in [1, 2, 4, 8, 32, 256]:
        report(f"hidden={n}", DIGITS, hidden=n)

    # 3. Met en zonder ReLU, op de cijfers en op de ringen
    section("activation")
    report("digits, ReLU", DIGITS, use_relu=True)
    report("digits, linear", DIGITS, use_relu=False)
    report("rings, ReLU", RINGS, use_relu=True, epochs=200)
    report("rings, linear", RINGS, use_relu=False, epochs=200)

    # 4. Startgewichten willekeurig of allemaal nul
    section("initialization")
    report("He init", DIGITS, init="he")
    report("all zeros", DIGITS, init="zeros")

    # 5. Dezelfde instellingen met andere seeds: laat zien hoeveel toeval meespeelt
    section("seeds")
    for seed in [0, 1, 2, 3, 4]:
        report(f"seed={seed}", DIGITS, seed=seed)

    # Eigen experimenten hierboven toevoegen, vóór deze regel
    save_results(Path(__file__).parent / "data" / "experiment_results.csv")
