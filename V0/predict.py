"""Herkent cijfers uit een CSV-bestand met het getrainde PyTorch-model.

Gebruik:
    python pytorch_mlp.py              # trainen en digits_model.pt opslaan
    python predict.py                  # data/test_digits.csv voorspellen
    python predict.py pad/naar/bestand.csv

CSV-formaat: een kopregel, daarna één cijfer per regel: label, pixel0 ... pixel63
(pixelwaarden 0-16, rij voor rij vanaf linksboven in het 8x8-plaatje).
"""
import csv
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).parent
WEIGHTS = HERE / "digits_model.pt"
HIDDEN = 32  # moet gelijk zijn aan HIDDEN in pytorch_mlp.py


def load_csv(path):
    """Leest labels en pixels uit het CSV-bestand; pixels worden geschaald naar 0-1."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))[1:]  # kopregel overslaan
    labels = torch.tensor([int(r[0]) for r in rows])
    pixels = torch.tensor([[float(v) for v in r[1:]] for r in rows]) / 16.0
    return pixels, labels


def ascii_digit(pixels):
    """Tekent een cijfer als tekst: # = veel inkt, . = een beetje, spatie = leeg."""
    return "\n".join(
        "".join("#" if v > 0.5 else "." if v > 0.1 else " " for v in row)
        for row in pixels.view(8, 8).tolist()
    )


def main():
    if not WEIGHTS.exists():
        sys.exit("No trained model found. Run `python pytorch_mlp.py` first.")

    # Zelfde netwerk opbouwen als in pytorch_mlp.py en de getrainde gewichten inladen
    model = nn.Sequential(nn.Linear(64, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 10))
    model.load_state_dict(torch.load(WEIGHTS))
    model.eval()

    # Bestand uit de opdrachtregel, of anders het standaard testbestand
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "test_digits.csv"
    X, y = load_csv(path)

    # Kansen per cijfer berekenen; het cijfer met de hoogste kans is de gok
    with torch.no_grad():
        probs = torch.softmax(model(X), dim=1)
    confidence, predicted = probs.max(dim=1)

    # Score tonen, en elk fout herkend cijfer als tekstplaatje
    wrong = (predicted != y).nonzero().flatten().tolist()
    print(f"{path.name}: {len(y) - len(wrong)}/{len(y)} correct ({(predicted == y).float().mean():.1%})")

    for i in wrong:
        print(f"\nRow {i + 1}: predicted {predicted[i].item()} ({confidence[i]:.0%}), actual {y[i].item()}")
        print(ascii_digit(X[i]))


if __name__ == "__main__":
    main()
