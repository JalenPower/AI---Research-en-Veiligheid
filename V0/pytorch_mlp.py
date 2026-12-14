"""Het netwerk uit numpy_mlp.py, nagebouwd in PyTorch.

Zelfde opbouw (64 -> 32 -> 10), loss en instellingen als de NumPy-versie;
autograd vervangt de zelfgeschreven backward pass. De getrainde gewichten worden
opgeslagen in digits_model.pt, zodat predict.py ze kan gebruiken.
"""
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.datasets import load_digits

# Instellingen
SEED = 0               # zelfde seed = zelfde uitkomst
HIDDEN = 32            # aantal neuronen in de verborgen laag (ook aanpassen in predict.py)
LEARNING_RATE = 0.1    # hoe groot elke stap is
BATCH_SIZE = 32        # aantal afbeeldingen per update
EPOCHS = 30            # aantal keer door alle trainingsdata

torch.manual_seed(SEED)

# Data als tensors (de PyTorch-versie van NumPy-arrays), pixels geschaald naar 0-1.
# Geen one-hot nodig: CrossEntropyLoss gebruikt het cijfer zelf als label.
digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
y = torch.tensor(digits.target, dtype=torch.long)

# Husselen en verdelen: 80% om te trainen, 20% om te testen
idx = torch.randperm(len(X))
split = int(0.8 * len(X))
X_train, y_train = X[idx[:split]], y[idx[:split]]
X_test, y_test = X[idx[split:]], y[idx[split:]]

# Het netwerk: lagen die na elkaar worden uitgevoerd (dit is de forward pass)
model = nn.Sequential(
    nn.Linear(64, HIDDEN),   # maakt zelf W1 en b1 aan
    nn.ReLU(),
    nn.Linear(HIDDEN, 10),   # maakt zelf W2 en b2 aan, geeft 10 scores
)
print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

loss_fn = nn.CrossEntropyLoss()  # softmax + cross-entropy in één stap
optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)  # regel voor de update


@torch.no_grad()  # bij meten zijn geen gradiënten nodig
def evaluate(X, y):
    """Geeft loss en nauwkeurigheid terug."""
    logits = model(X)
    return loss_fn(logits, y).item(), (logits.argmax(dim=1) == y).float().mean().item()


for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(X_train))  # elke epoch een andere volgorde
    for start in range(0, len(order), BATCH_SIZE):
        b = order[start:start + BATCH_SIZE]
        loss = loss_fn(model(X_train[b]), y_train[b])  # forward pass + loss
        optimizer.zero_grad()  # oude gradiënten wissen (PyTorch telt ze anders bij elkaar op)
        loss.backward()        # backward pass: autograd berekent alle gradiënten
        optimizer.step()       # update: elk gewicht een stapje tegen de gradiënt in

    # Elke 5 epochs de voortgang tonen
    if epoch % 5 == 0 or epoch == EPOCHS - 1:
        model.eval()
        train_loss, train_acc = evaluate(X_train, y_train)
        _, test_acc = evaluate(X_test, y_test)
        print(f"epoch {epoch:2d} | loss {train_loss:.3f} | train {train_acc:.1%} | test {test_acc:.1%}")

# Getrainde gewichten opslaan naast dit script
weights_path = Path(__file__).parent / "digits_model.pt"
torch.save(model.state_dict(), weights_path)
print(f"Saved weights to {weights_path.name}")
