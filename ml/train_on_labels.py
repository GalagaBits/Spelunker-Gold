"""Continue training the network with your hand labels, and measure whether they helped.

Run:  docker compose exec -T db psql -U spelunker spelunker_gold < ml/export_labels.sql > $WORK/labels.csv
      python ml/train_on_labels.py     then: python ml/catalog.py labels     ($WORK is set in data.py)

Every batch is 24 simulated windows and 8 labelled real ones, so nothing learned before is forgotten.
Your labels can't also grade the network they trained. So it is first trained five times, each time
without a fifth of the programs, and graded only on those. The final network then uses every label.
Watch it at http://127.0.0.1:8050/anomalies/training.html
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy

from catalog import SITE
from data import FITS, KINDS, WINDOW, WORK, load_visit, prepare
from evaluate import score_kind
from model import DEVICE, find_events, load_model, predict, predict_file
from train import batches, choose_limits, load, overlaps

SITE_LABELS = SITE.with_name("site_labels")
STEPS, COPIES, FOLDS, UNKNOWN = 600, 8, 5, 255  # UNKNOWN marks frames you were not asked about


def load_tasks():
    """Your labels, each with its file's fits and its first and last frame."""
    tasks = pd.read_csv(WORK / "labels.csv", parse_dates=["start_utc", "end_utc"])
    tasks["answer"] = tasks.answer.replace("not an anomaly", "quiet")
    tasks["visit"], tasks["program"] = tasks.file_name.str.split("_").str[0], tasks.file_name.str[2:7]
    rows = {}
    for visit, group in tasks.groupby("visit"):
        for info, channels in load_visit(FITS / f"{visit}.npz"):
            for task in group[group.file_name == info["file"]].itertuples():
                first, last = [round(((time - pd.Timestamp("1858-11-17")) / pd.Timedelta(days=1) - info["start"])
                                     / (info["end"] - info["start"]) * len(channels)) for time in (task.start_utc, task.end_utc)]
                first = min(max(first, 0), len(channels) - 1)
                rows[task.Index] = channels, first, min(max(last, first + 1), len(channels))
    return tasks.join(pd.DataFrame.from_dict(rows, orient="index", columns=["channels", "first", "last"]))


def real_windows(tasks, rng):
    """Network inputs and labels: every labelled event, cut out at COPIES random positions."""
    inputs, labels = [], []
    for task in tasks[tasks.answer.isin(KINDS)].itertuples():  # "other" and "unsure" teach nothing
        edges = sorted([max(0, task.last - WINDOW), min(task.first, max(0, len(task.channels) - WINDOW))])
        for start in rng.integers(edges[0], edges[1] + 1, COPIES):
            label = np.full(WINDOW, UNKNOWN, np.uint8)
            label[max(0, task.first - start):task.last - start] = KINDS.index(task.answer)
            inputs.append(prepare(task.channels[start:start + WINDOW]).astype(np.float16))
            labels.append(label)
    return {"inputs": np.stack(inputs), "labels": np.stack(labels)}


def show_progress(rounds, **now):
    """Write what training.html draws: per round, the (labels, simulated) loss of each epoch."""
    (SITE_LABELS / "progress.json").write_text(json.dumps({"rounds": rounds, "of": FOLDS + 1, "steps": STEPS, **now}))


def forever(data, rng, size):
    while True:
        yield from batches(data, rng, size)


def train(tasks, simulated, weights, rounds, started):
    """Start from the network trained on simulated events and add these labels."""
    torch.manual_seed(0)
    rng, model = np.random.default_rng(0), load_model()  # stays in eval mode: its batch averages are kept
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-4, total_steps=STEPS)
    real = forever(real_windows(tasks, rng), rng, 8)
    epoch, losses = round(tasks.answer.isin(KINDS).sum() / 8), []  # steps to see every label about once
    rounds.append([])
    for step, (fake_inputs, fake_labels), (inputs, labels) in zip(range(1, STEPS + 1), forever(simulated, rng, 24), real):
        answer = model(torch.cat([fake_inputs, inputs]))
        known = labels != UNKNOWN
        loss = cross_entropy(answer[24:], labels, ignore_index=UNKNOWN, reduction="none")
        real_loss = (loss.sum(1) / known.sum(1)).mean()  # a one-frame flash counts as much as a long event
        fake_loss = cross_entropy(answer[:24], fake_labels, weights)
        optimizer.zero_grad()
        (real_loss + fake_loss).backward()
        optimizer.step()
        schedule.step()
        losses.append(torch.stack([real_loss, fake_loss]).detach())
        if step % epoch == 0:
            rounds[-1].append(torch.stack(losses[-epoch:]).mean(0).tolist())
            show_progress(rounds, step=step, started=started, now=time.time())
    return model


def named(model, limits, task):
    """The kinds the network reports during one labelled event."""
    events = find_events(predict_file(model, task.channels), limits)
    return {e[0] for e in events if overlaps(e, ("", task.first, task.last), 2)}


def scores(tasks):
    """Per answer: how many events the old and new network report, and report by the right name."""
    rows = {}
    for answer, group in tasks.groupby("answer"):
        rows[answer] = {"labels": len(group)}
        for name in ("before", "after"):
            rows[answer][name] = int(group[name].map(bool).sum())
            rows[answer][f"{name}_named"] = int(sum(answer in kinds for kinds in group[name]))
    return rows


def simulated_scores(model, limits, test, truth):
    found = [find_events(p[:, :n], limits) for p, n in zip(predict(model, test["inputs"]), test["length"])]
    return {kind: score_kind(truth, found, kind) for kind in KINDS[1:]}


def main():
    SITE_LABELS.mkdir(exist_ok=True)
    rounds, started = [], time.time()
    show_progress(rounds, step=0, started=started, now=started)
    tasks, simulated, tune, test = load_tasks(), load("train"), load("tune"), load("test")
    truth, test_truth = [[row[0] for row in pd.read_pickle(WORK / f"{name}_events.pkl")] for name in ("tune", "test")]
    counts = np.bincount(simulated["labels"].ravel(), minlength=len(KINDS))
    weights = torch.tensor((counts[0] / counts) ** 0.4, dtype=torch.float32).to(DEVICE)  # as in train.py
    limits_of = lambda model: choose_limits(predict(model, tune["inputs"]), truth, tune["length"])

    old, old_limits = load_model(), json.loads((WORK / "training.json").read_text())["limits"]
    tasks["before"] = [named(old, old_limits, task) for task in tasks.itertuples()]
    fold = dict(zip(np.random.default_rng(0).permutation(tasks.program.unique()), np.arange(999) % FOLDS))
    tasks["fold"] = tasks.program.map(fold)
    for k in range(FOLDS):
        model, held_out = train(tasks[tasks.fold != k], simulated, weights, rounds, started), tasks[tasks.fold == k]
        limits = limits_of(model)
        tasks.loc[held_out.index, "after"] = pd.Series([named(model, limits, t) for t in held_out.itertuples()], held_out.index)
        print(f"part {k + 1} of {FOLDS}: graded on {len(held_out)} labels", flush=True)

    model = train(tasks, simulated, weights, rounds, started)
    limits = limits_of(model)
    torch.save(model.state_dict(), WORK / "model_labels.pt")
    (WORK / "training_labels.json").write_text(json.dumps({"limits": limits}))
    tasks.drop(columns="channels").to_pickle(WORK / "labels_graded.pkl")
    results = {"real": scores(tasks), "simulated": {"before": simulated_scores(old, old_limits, test, test_truth),
                                                    "after": simulated_scores(model, limits, test, test_truth)}}
    show_progress(rounds, step=STEPS, started=started, now=time.time(), done=True)
    (SITE_LABELS / "label_results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results), "\nlimits", limits)


if __name__ == "__main__":
    main()
