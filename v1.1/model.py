# Mini GPT: een klein taalmodel dat tekst letter voor letter voorspelt.

# Hier staat alleen hoe het model in elkaar zit. generate.py maakt het model
# aan en laat het tekst schrijven.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Tokenizer:
    # Zet tekst om in getallen en weer terug. Elke letter krijgt een eigen nummer.

    def __init__(self, text):
        self.chars = sorted(set(text))  # alle tekens die in de tekst voorkomen
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}  # letter -> nummer
        self.itos = {i: ch for i, ch in enumerate(self.chars)}  # nummer -> letter

    def encode(self, text):
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


class Head(nn.Module):
    # Eén attention-head. Elke letter kijkt terug naar de letters ervoor
    # en beslist zelf welke daarvan belangrijk zijn.

    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)  # waar ben ik naar op zoek?
        self.key = nn.Linear(n_embd, head_size, bias=False)    # wat heb ik zelf te bieden?
        self.value = nn.Linear(n_embd, head_size, bias=False)  # wat geef ik door als iemand mij kiest?
        # Een driehoek van enen. Letter 5 mag letter 0 t/m 5 zien, maar niet 6 en verder.
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        T = x.shape[1]  # hoeveel letters we nu hebben
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Hoe goed past elke vraag bij elke sleutel? Delen door de wortel houdt de getallen klein.
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        # Toekomst afplakken: -inf wordt na softmax precies 0
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)  # elke rij telt op tot 1

        return weights @ v  # een gewogen mix van de values


class MultiHeadAttention(nn.Module):
    # Een paar heads naast elkaar. Elke head kan op iets anders letten.

    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)  # de resultaten weer samenvoegen

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)  # alle heads achter elkaar plakken
        return self.proj(out)


class FeedForward(nn.Module):
    # Een klein netwerk, net als ons cijfer-netwerk. Hier 'denkt' elke letter
    # in zijn eentje na over wat hij net bij attention heeft opgehaald.

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # eerst breder maken
            nn.GELU(),                      # een zachtere versie van ReLU
            nn.Linear(4 * n_embd, n_embd),  # en weer terug naar de oude grootte
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    # Eén laag van de transformer: eerst praten (attention), dan nadenken (feed-forward).

    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)  # houdt de getallen netjes op schaal
        self.attn = MultiHeadAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        # "x + ..." heet een residual: we tellen iets op in plaats van alles te vervangen.
        # Zo blijft de oude informatie bewaard en leert een diep model veel makkelijker.
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    # Het hele model: letters erin, voor elke positie een gok voor de volgende letter eruit.

    def __init__(self, vocab_size, block_size=64, n_embd=64, n_head=4, n_layer=4):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)  # elke letter krijgt een eigen vector
        self.pos_emb = nn.Embedding(block_size, n_embd)    # elke plek krijgt ook een vector
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)  # vector -> een score voor elke letter

        self.apply(self._init_weights)

    def _init_weights(self, module):
        # Kleine willekeurige startwaarden. Zo begint het model zonder voorkeur
        # en is elke letter ongeveer even waarschijnlijk.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        pos = torch.arange(T, device=idx.device)

        x = self.token_emb(idx) + self.pos_emb(pos)  # wat de letter is + waar hij staat
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # scores voor de volgende letter, op elke positie

        loss = None
        if targets is not None:
            # Zelfde loss als bij de cijfers, maar nu met een "klas" per letter
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        # Schrijft letter voor letter verder. Elke nieuwe letter wordt weer input.
        for _ in range(max_new_tokens):
            context = idx[:, -self.block_size:]  # het model kan maar block_size letters terugkijken
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature  # alleen de gok na de laatste letter telt
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # gooi een gewogen dobbelsteen
            idx = torch.cat([idx, next_id], dim=1)
        return idx
