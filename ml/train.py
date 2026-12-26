"""Train the network on the simulated events, then choose how sure it must be to report one.

Run:  python ml/train.py [epochs]
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from data import KINDS, WORK
from model import DEVICE, AnomalyNet, find_events, predict


def load(name):
    with np.load(WORK / f"{name}.npz") as z:
        return {key: z[key] for key in z.files}


def batches(data, rng, size=32):
    order = rng.permutation(len(data["labels"]))
    for k in range(0, len(order) - size + 1, size):
        pick = np.sort(order[k:k + size])
        inputs = torch.from_numpy(data["inputs"][pick].astype(np.float32)).to(DEVICE)
        if rng.random() < 0.5:  # mirrored positions are just as real
            inputs[:, :2] *= -1
        yield inputs, torch.from_numpy(data["labels"][pick].astype(np.int64)).to(DEVICE)


def overlaps(a, b, slack=16):
    return a[1] < b[2] + slack and b[1] < a[2] + slack


def choose_limits(probability, truth, lengths):
    """For each kind, the confidence limit with the best balance (F1) of finds and false alarms."""
    found = [find_events(p[:, :n], dict.fromkeys(KINDS, 0)) for p, n in zip(probability, lengths)]
    limits = {}
    for kind in KINDS[1:]:
        scores = []
        for limit in np.arange(0.3, 0.991, 0.03):
            hits = alarms = total = 0
            for events, real in zip(found, truth):
                events = [e for e in events if e[0] == kind and e[3] >= limit]
                real = [t for t in real if t[0] == kind]
                hits += sum(any(overlaps(t, e) for e in events) for t in real)
                alarms += sum(not any(overlaps(e, t) for t in real) for e in events)
                total += len(real)
            scores.append((2 * hits / max(total + hits + alarms, 1), limit))
        limits[kind] = round(float(max(scores)[1]), 2)
    return limits


def main(epochs):
    torch.manual_seed(0)
    rng, train, tune = np.random.default_rng(0), load("train"), load("tune")
    counts = np.bincount(train["labels"].ravel(), minlength=len(KINDS))
    weights = torch.tensor((counts.sum() / counts) ** 0.4, dtype=torch.float32)  # rare kinds count more
    loss_of = torch.nn.CrossEntropyLoss(weights / weights[0]).to(DEVICE)
    model, steps = AnomalyNet().to(DEVICE), epochs * (len(train["labels"]) // 32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps)
    history, best = [], np.inf
    for epoch in range(epochs):
        model.train()
        began, losses = time.time(), []
        for inputs, labels in batches(train, rng):
            loss = loss_of(model(inputs), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
        model.eval()
        with torch.no_grad():
            tune_loss = np.mean([loss_of(model(x), y).item() for x, y in batches(tune, np.random.default_rng(0))])
        history.append((epoch + 1, torch.stack(losses).mean().item(), tune_loss))
        print(f"epoch {epoch + 1}: train {history[-1][1]:.4f}, tune {tune_loss:.4f}, {time.time() - began:.0f} s", flush=True)
        if tune_loss < best:
            best = tune_loss
            torch.save(model.state_dict(), WORK / "model.pt")
    model.load_state_dict(torch.load(WORK / "model.pt"))
    truth = [row[0] for row in pd.read_pickle(WORK / "tune_events.pkl")]
    limits = choose_limits(predict(model, tune["inputs"]), truth, tune["length"])
    (WORK / "training.json").write_text(json.dumps({"history": history, "limits": limits}))
    print("confidence limits", limits)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
