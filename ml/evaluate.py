"""Test the network on programs it has never seen and draw the performance plots.

Run after train.py and catalog.py:  python ml/evaluate.py     Plots and results.json go to WORK/site/plots.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np
import pandas as pd

from data import CHANNELS, FITS, FRAME, KINDS, RULES, WORK, load_visit, split_of
from model import find_events, load_model, predict, predict_file
from train import load, overlaps

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOTS = WORK / "site" / "plots"
EVENTS = KINDS[1:]
BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
SIZE_UNITS = {"shaking": "swing, pixels", "blur": "share of brightness lost", "movement": "distance, pixels",
              "shape change": "change in brightness (fraction)", "pixel flash": "size, × noise"}
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": GREY, "xtick.color": GREY,
    "ytick.color": GREY, "text.color": INK, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "figure.constrained_layout.use": True})


def rule_events(channels):
    """Everything the rule-based search flags, as (start, end) frames, whatever name it would get."""
    sys.path.append(str(RULES.parent))
    import detect
    import series
    x, y, amp, sx, sy, stretch, background, misfit, leftover = channels.astype(float).T
    failed = np.isnan(x)
    f = dict(x=x, y=y, amp=amp, sx=sx, sy=sy, e2=stretch, offset=background, rms=misfit,
             left=np.where(failed, 0, leftover), flux=2 * np.pi * amp * sx * sy * np.sqrt(1 - stretch**2),
             theta=x * 0, total=x * 0, major=sx, minor=sy, ok=~failed, leftpix=np.zeros(len(x)), t=np.arange(len(x)) * FRAME)
    b = series.binned(f)
    found, mask = detect.excursions(f, b, 0, 1)
    times = [(e["t0"], e["t1"]) for e in found] + [(e["t"], e["t"]) for e in detect.steps(b, mask, 0, 1, f)]
    times += [(h[2], h[2]) for h in detect.hits(f, 0) if h[1] == "hit"]
    return [("any", int(a / FRAME), int(b / FRAME) + 1, 1.0) for a, b in times]


def table_of(truth, found, rules):
    """One row per fake event: what each method made of it."""
    rows = []
    for events, answers, flagged in zip(truth, found, rules):
        for event in events:
            near = [a for a in answers if overlaps(event, a)]
            same = [a for a in near if a[0] == event[0]]
            best = max(same or near, key=lambda a: a[3], default=None)
            rows.append((event[0], event[3], best[0] if best else "missed", any(overlaps(event, r) for r in flagged),
                         (best[1] - event[1]) * FRAME if same else np.nan))
    return pd.DataFrame(rows, columns=["kind", "size", "named", "rules", "start_error"])


def false_alarms(truth, found):
    return [a for events, answers in zip(truth, found) for a in answers if not any(overlaps(a, e) for e in events)]


def save(figure, name):
    figure.savefig(PLOTS / f"{name}.png")
    plt.close(figure)


def plot_training(history):
    epoch, train, tune = zip(*history)
    figure, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(epoch, train, color=BLUE, lw=2, label="Training programs")
    ax.plot(epoch, tune, color=ORANGE, lw=2, label="Programs held back for tuning")
    ax.set(title="Learning curve", xlabel="Passes through the training data", ylabel="Error (loss)", yscale="log")
    ax.legend()
    save(figure, "training")


def plot_matrix(counts, title, ylabel, xlabel, name):
    share = counts.div(counts.sum(axis=1).clip(lower=1), axis=0)
    figure, ax = plt.subplots(figsize=(8, 0.5 * len(counts) + 1.9))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (row, col), value in np.ndenumerate(share.to_numpy()):
        ax.text(col, row, f"{value:.0%}", ha="center", va="center", color="white" if value > 0.55 else INK)
    ax.set_xticks(range(len(share.columns)), share.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(share)), [f"{kind} ({total:,})" for kind, total in counts.sum(axis=1).items()])
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(False)
    save(figure, name)


def plot_scores(scores):
    figure, ax = plt.subplots(figsize=(8, 3.8))
    row = np.arange(len(scores))
    for shift, column, color, label in ((-0.2, "recall", BLUE, "Found: share of fake events found and named correctly"),
                                        (0.2, "precision", ORANGE, "Correct: share of reports that were right")):
        bars = ax.barh(row + shift, scores[column], 0.36, color=color, label=label)
        ax.bar_label(bars, [f"{v:.0%}" for v in scores[column]], padding=3, color=INK, fontsize=9)
    ax.set_yticks(row, scores.index)
    ax.set(title="Found and correct, by kind", xlim=(0, 1.08))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.invert_yaxis()
    figure.legend(*ax.get_legend_handles_labels(), loc="outside lower left")
    save(figure, "scores")


def plot_sensitivity(table):
    """How the chance of being noticed grows with the size of the event."""
    figure, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, (kind, unit) in zip(axes.flat, SIZE_UNITS.items()):
        part = table[table.kind == kind]
        edges = np.unique(part["size"].quantile(np.linspace(0, 1, 9)))
        groups = part.groupby(pd.cut(part["size"], edges, include_lowest=True), observed=True)
        x = groups["size"].median()
        ax.plot(x, groups["rules"].mean(), "o-", color=ORANGE, lw=2, ms=5, label="Current rules")
        ax.plot(x, groups["named"].agg(lambda n: (n != "missed").mean()), "o-", color=BLUE, lw=2, ms=5, label="Neural network")
        ax.set(title=kind.capitalize(), xscale="log", xlabel=unit, ylim=(0, 1.03))
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 3)))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0, 0].set_ylabel("Events noticed")
    axes[1, 0].set_ylabel("Events noticed")
    axes[1, 2].axis("off")
    axes[1, 2].legend(*axes[0, 0].get_legend_handles_labels(), loc="center")
    figure.suptitle("How small an event can each method notice?", x=0.01, ha="left", weight="bold")
    save(figure, "sensitivity")


def plot_tradeoff(everything, truth):
    """Precision against recall as the confidence limit moves."""
    figure, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True)
    for ax, kind in zip(axes.flat, EVENTS):
        curve = [score_kind(truth, everything, kind, limit) for limit in np.linspace(0.2, 0.995, 40)]
        recall, precision = zip(*curve)
        ax.plot(recall, precision, color=BLUE, lw=2)
        ax.set(title=kind.capitalize(), xlim=(0, 1.02), ylim=(0, 1.02))
    figure.supxlabel("Share of events found", color=GREY)
    figure.supylabel("Share of reports that are right", color=GREY)
    figure.suptitle("The trade-off: stricter limits miss more, but raise fewer false alarms", x=0.01, ha="left", weight="bold")
    save(figure, "tradeoff")


def plot_confidence(everything, truth):
    """When the network says 80%, is it right 80% of the time?"""
    answers = [(a[3], any(a[0] == e[0] and overlaps(a, e) for e in events))
               for events, found in zip(truth, everything) for a in found]
    data = pd.DataFrame(answers, columns=["confidence", "right"])
    groups = data.groupby(pd.cut(data.confidence, np.linspace(0.3, 1, 8)), observed=True)
    figure, ax = plt.subplots(figsize=(5.5, 4.4))
    ax.plot([0.3, 1], [0.3, 1], color=GREY, lw=1, ls="--", label="If it could")
    ax.plot(groups.confidence.mean(), groups.right.mean(), "o-", color=BLUE, lw=2, label="Neural network")
    ax.set(title="Can its score be read as a probability?", xlabel="Score it reports", ylabel="Share actually right", ylim=(0, 1.02))
    ax.legend()
    save(figure, "confidence")


def plot_timing(table):
    figure, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(table.start_error.clip(-3, 3), bins=np.arange(-3, 3.05, 0.1), color=BLUE)
    ax.set(title="How well it finds the start of an event", xlabel="Reported start minus true start, seconds", ylabel="Events")
    save(figure, "timing")


def plot_examples(test, probability, rows):
    """One clear fake event of each kind: the data on top, the network's answer below."""
    figure, axes = plt.subplots(2, 6, figsize=(17, 4.6), sharex="col", height_ratios=[2, 1])
    shows = {"shaking": 0, "blur": 2, "movement": 0, "shape change": 2, "pixel flash": 8, "lost star": 9}
    clear = {"shaking": 0.1, "blur": 0.3, "movement": 0.1, "shape change": 0.02, "pixel flash": 50, "lost star": 1}
    for column, kind in enumerate(EVENTS):
        k = next(k for k, (events, _) in enumerate(rows) if len(events) == 1 and events[0][0] == kind
                 and events[0][3] >= clear[kind] and 600 < events[0][1] < test["length"][k] - 600)
        _, start, end, _ = rows[k][0][0]
        view = slice(max(0, start - 500), min(test["length"][k], end + 500))
        seconds = (np.arange(view.start, view.stop) - start) * FRAME
        top, bottom = axes[:, column]
        failed = np.isnan(rows[k][1][view, 0])
        top.plot(seconds, failed if kind == "lost star" else rows[k][1][view, shows[kind]], color=BLUE, lw=0.8)
        top.set(title=kind.capitalize(), ylabel="fit failed" if kind == "lost star" else CHANNELS[shows[kind]])
        bottom.fill_between(seconds, probability[k, KINDS.index(kind), view], color=ORANGE, lw=0)
        bottom.set(ylim=(0, 1.02), xlabel="seconds from true start")
    axes[1, 0].set_ylabel("network’s score")
    save(figure, "examples")


def agreement():
    """Real anomalies from the test programs: the rules' name (rows) against the network's (columns)."""
    network, rules, groups = pd.read_pickle(WORK / "catalog.pkl"), pd.read_pickle(RULES), json.loads(RULES.with_name("types.json").read_text())
    names = {key: name for key, name, *_ in groups}
    rules = rules[rules.program.map(lambda p: split_of(int(p)) == "test") & ~rules.type.isin(["hot_pixel", "flicker_pixel"])]
    network, answers = dict(tuple(network.groupby("visit"))), []
    for visit, on, off in zip(rules.visit, rules.mjd, rules.mjd + rules.dur / 86400):
        near = network.get(visit)
        near = near[(near.mjd < off + 1 / 86400) & (near.end_mjd > on - 1 / 86400)] if near is not None else ()
        shared = [min(off, b) - max(on, a) for a, b in zip(near.mjd, near.end_mjd)] if len(near) else []
        answers.append(near.kind.iloc[int(np.argmax(shared))] if shared else "missed")
    counts = pd.crosstab(rules.type.map(names).to_numpy(), np.array(answers))
    return counts.reindex(columns=EVENTS + ["missed"], fill_value=0).sort_values(EVENTS, ascending=False)


def score_kind(truth, found, kind, limit=0.0):
    """(share of events found, share of reports that are right) for one kind."""
    hits = total = right = reports = 0
    for events, answers in zip(truth, found):
        events = [e for e in events if e[0] == kind]
        answers = [a for a in answers if a[0] == kind and a[3] >= limit]
        hits += sum(any(overlaps(e, a) for a in answers) for e in events)
        right += sum(any(overlaps(a, e) for e in events) for a in answers)
        total, reports = total + len(events), reports + len(answers)
    return hits / max(total, 1), right / reports if reports else np.nan


def hat_p_14(model, limits):
    """The two published mirror tilts, plus the network's shape-change confidence near them."""
    tilts, out = {"10:30:41": 0, "11:23:19": 0}, []
    for info, channels in load_visit(FITS / "jw01442001001.npz"):
        probability = predict_file(model, channels)
        for clock in tilts:
            hours, minutes, seconds = map(int, clock.split(":"))
            mjd = 59701 + (hours + minutes / 60 + seconds / 3600) / 24
            if info["start"] < mjd < info["end"]:
                frame = int((mjd - info["start"]) / (info["end"] - info["start"]) * len(channels))
                near = [e for e in find_events(probability, limits) if overlaps(("", frame, frame + 1), e, 80)]
                near_confidence = float(probability[KINDS.index("shape change"), max(0, frame - 80):frame + 80].max())
                out.append({"time": clock, "confidence": round(near_confidence, 3), "found": [e[0] for e in near]})
    return out


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    training = json.loads((WORK / "training.json").read_text())
    limits, model, test = training["limits"], load_model(), load("test")
    rows = pd.read_pickle(WORK / "test_events.pkl")
    truth = [events for events, _ in rows]
    probability = predict(model, test["inputs"])
    everything = [find_events(p[:, :n], dict.fromkeys(KINDS, 0)) for p, n in zip(probability, test["length"])]
    found = [[e for e in events if e[3] >= limits[e[0]]] for events in everything]
    with ProcessPoolExecutor(7) as pool:
        rules = list(pool.map(rule_events, [channels for _, channels in rows], chunksize=16))
    table = table_of(truth, found, rules)
    scores = pd.DataFrame({kind: score_kind(truth, found, kind) for kind in EVENTS}, index=["recall", "precision"]).T
    hours = test["length"].sum() * FRAME / 3600
    quiet = [k for k, events in enumerate(truth) if not events]
    quiet_hours = test["length"][quiet].sum() * FRAME / 3600

    plot_training(training["history"])
    plot_scores(scores)
    plot_matrix(pd.crosstab(table.kind, table.named).reindex(index=EVENTS, columns=EVENTS + ["missed"], fill_value=0),
                "What the network called each fake event", "Fake event", "Network’s answer", "confusion")
    plot_sensitivity(table)
    plot_tradeoff(everything, truth)
    plot_confidence(everything, truth)
    plot_timing(table)
    plot_examples(test, probability, rows)
    real = agreement()
    plot_matrix(real, "Real anomalies: the rules’ name against the network’s", "Named by the rules", "Network’s answer", "agreement")
    results = {
        "limits": limits, "windows": len(rows), "hours": hours, "events": len(table),
        "programs": len({v[:7] for v in test["visit"]}), "scores": scores.round(4).to_dict("index"),
        "noticed": {"network": float((table.named != "missed").mean()), "rules": float(table.rules.mean())},
        "noticed_by_kind": table.assign(network=table.named != "missed").groupby("kind")[["network", "rules"]].mean().round(4).to_dict("index"),
        "false_alarms_per_hour": {"network": len(false_alarms(truth, found)) / hours, "rules": len(false_alarms(truth, rules)) / hours},
        "false_alarm_kinds": pd.Series([a[0] for a in false_alarms(truth, found)]).value_counts().to_dict(),
        "quiet": {"hours": quiet_hours, "network": sum(len(found[k]) for k in quiet), "rules": sum(len(rules[k]) for k in quiet)},
        "real_events_also_found": float(1 - real["missed"].sum() / real.to_numpy().sum()),
        "median_start_error": float(table.start_error.abs().median()), "hat_p_14": hat_p_14(model, limits)}
    (PLOTS / "results.json").write_text(json.dumps(results, indent=1))
    table.to_pickle(WORK / "test_table.pkl")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
