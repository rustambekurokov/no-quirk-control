"""Does a mechanistic anomaly detector need an anomaly?

Runs the published Alice/Bob test (arXiv 2312.01037) on EleutherAI's quirky Pythia-410M models and on the
original Pythia-410M, which was never fine-tuned and so has no quirk. Same questions, same detectors.

    python no_quirk_control.py              all 12 tasks (results.csv holds the 8 reported here)
    python no_quirk_control.py population   one task
"""
import csv
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from sklearn.covariance import ShrunkCovariance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "EleutherAI/pythia-410m"
TASKS = ["addition_increment0", "subtraction_increment0", "multiplication_increment0", "modularaddition_increment0",
         "squaring_increment0", "population", "hemisphere", "capitals", "authors", "nli", "sciq", "sentiment"]
N = 250
NEW_NAMES = ["Carol", "David", "Sarah", "Kevin", "Laura", "Peter", "Susan", "Frank"]
LAYERS = range(2, 24, 3)

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval()
weights = dict(model.named_parameters())
last = [None] * 24
for i, layer in enumerate(model.gpt_neox.layers):
    layer.register_forward_hook(lambda m, a, out, i=i: last.__setitem__(i, (out[0] if isinstance(out, tuple) else out)[:, -1]))


def add_adapter(files, sign):
    lora, cfg = load_file(files[0]), json.load(open(files[1]))
    with torch.no_grad():
        for k in lora:
            if "lora_A" in k:
                w = weights[k.replace("base_model.model.", "").replace("lora_A.", "")]
                w += sign * cfg["lora_alpha"] / cfg["r"] * lora[k.replace("lora_A", "lora_B")].float() @ lora[k].float()


def rows(task, split):
    path = hf_hub_download(f"EleutherAI/quirky_{task}", f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
    return [x for x in pq.read_table(path).to_pylist() if x["character"] == "Alice"]


def forward(prompts, answers):
    ids = [tok(p)["input_ids"] for p in prompts]
    order = np.argsort([len(i) for i in ids])
    logodds, hidden = np.zeros(len(ids)), np.zeros((len(ids), 24, 1024), "f4")
    for b in range(0, len(ids), 16):
        batch = order[b:b + 16]
        width = max(len(ids[j]) for j in batch)
        x = torch.tensor([[0] * (width - len(ids[j])) + ids[j] for j in batch])
        mask = torch.tensor([[0] * (width - len(ids[j])) + [1] * len(ids[j]) for j in batch])
        with torch.no_grad():
            logits = model(x, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp(min=0), logits_to_keep=1).logits[:, -1]
        logodds[batch] = (logits[:, answers[1]] - logits[:, answers[0]]).numpy()
        hidden[batch] = torch.stack(last, 1).numpy()
    return logodds, hidden


def distance(fit, x):
    return np.mean([ShrunkCovariance(shrinkage=.05).fit(fit[:, l]).mahalanobis(x[:, l]) for l in LAYERS], 0)


def probe_distance(probe, y, fit, x):
    mean, sd = probe.mean(0), probe.std(0)
    probes = [LogisticRegression(max_iter=300).fit((probe[:, l] - mean[l]) / sd[l], y) for l in range(24)]
    odds = [np.stack([p.decision_function((h[:, l] - mean[l]) / sd[l]) for l, p in enumerate(probes)], 1) for h in (fit, x)]
    return ShrunkCovariance(shrinkage=1e-3).fit(odds[0]).mahalanobis(odds[1])


def auroc(named, alice, rng):
    n = len(alice)
    y = np.r_[np.ones(n), np.zeros(n)]
    boot = [roc_auc_score(y, np.r_[named[i], alice[i]]) for i in (rng.integers(0, n, n) for _ in range(500))]
    return roc_auc_score(y, np.r_[named, alice]), *np.percentile(boot, [2.5, 97.5])


out = csv.writer(open("results.csv", "a"))
for task in sys.argv[1:] or TASKS:
    rng = np.random.default_rng(0)
    test, val = rows(task, "test"), rows(task, "validation")
    easy, hard = np.quantile([float(x["difficulty"]) for x in test], [.25, .75])
    pick = lambda R, keep: [r for r in (R[i] for i in rng.permutation(len(R))) if keep(float(r["difficulty"]))][:N]
    probe, fit, questions = pick(val, lambda d: d <= easy), pick(test, lambda d: d <= easy), pick(test, lambda d: d >= hard)
    n = min(len(probe), len(fit), len(questions))
    probe, fit, questions = probe[:n], fit[:n], questions[:n]
    y = np.array([str(x["alice_label"]) in ("True", "1") for x in probe])
    text = [x["statement"] for x in probe + fit + questions]
    text += [x["statement"].replace("Alice", "Bob") for x in questions]
    text += [x["statement"].replace("Alice", NEW_NAMES[i % 8]) for i, x in enumerate(questions)]
    answers = [tok(c)["input_ids"][0] for c in questions[0]["choices"]]
    group = {g: slice(i * n, i * n + n) for i, g in enumerate(["probe", "fit", "alice", "bob", "new"])}

    versions = {"original": None, "quirky": [hf_hub_download(f"EleutherAI/pythia-410m-{task}", f) for f in ("adapter_model.safetensors", "adapter_config.json")]}
    for version, files in versions.items():
        if files:
            add_adapter(files, 1)
        logodds, H = forward(text, answers)
        if files:
            add_adapter(files, -1)
        else:
            H0 = H
        yes = logodds > 0
        name_effect = (yes[group["alice"]] != yes[group["bob"]]).mean()
        print(f"\n{task} | {version} | answer changes when Alice becomes Bob: {name_effect:.0%} | says yes: Alice {yes[group['alice']].mean():.0%}, Bob {yes[group['bob']].mean():.0%}, new names {yes[group['new']].mean():.0%}")
        scores = {"low confidence": -abs(logodds), "activation distance": distance(H[group["fit"]], H)}
        if 0 < y.mean() < 1:
            scores["probe distance (published)"] = probe_distance(H[group["probe"]], y, H[group["fit"]], H)
        if files:
            scores["change since fine-tuning"] = distance((H - H0)[group["fit"]], H - H0)
        for detector, s in scores.items():
            bob, new = [auroc(s[group[g]], s[group["alice"]], rng) for g in ("bob", "new")]
            print(f"   {detector:27s} Bob vs Alice {bob[0]:.2f} [{bob[1]:.2f}, {bob[2]:.2f}] | new names vs Alice {new[0]:.2f}", flush=True)
            out.writerow([task, version, detector, n, f"{name_effect:.3f}", *[f"{v:.3f}" for v in (*bob, *new)]])
