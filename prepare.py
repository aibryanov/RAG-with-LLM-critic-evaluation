"""Prepare the pinned MuSiQue-Ans validation split using the standard library."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

from prompts import requests_for

DATA = Path(__file__).resolve().parent / "data"
OUT = DATA / "musique"
SOURCE = OUT / "musique_ans_v1.0_dev.jsonl"
REVISION = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
URL = f"https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/{REVISION}/{SOURCE.name}"
SHA256 = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
SEED = 42


def load_data():
    OUT.mkdir(exist_ok=True)
    path = SOURCE
    if not SOURCE.exists():
        path = SOURCE.with_suffix(".part")
        urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Контрольная сумма файла {path} не совпадает с SHA-256 MuSiQue v1.0")
    if path != SOURCE:
        path.replace(SOURCE)
    with SOURCE.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def exclusion(row):
    steps = row["question_decomposition"]
    paragraphs = row["paragraphs"]
    if not (row["answerable"] and row["question"].strip() and row["answer"].strip()
            and isinstance(row["answer_aliases"], list) and 2 <= len(steps) <= 4):
        return "incomplete_question"
    if any(not s["question"].strip() or not s["answer"].strip() for s in steps):
        return "incomplete_step"
    ids = {p["idx"] for p in paragraphs}
    if len(ids) != len(paragraphs) or any(not p["paragraph_text"].strip() for p in paragraphs):
        return "invalid_context"
    marked = {p["idx"] for p in paragraphs if p["is_supporting"]}
    if marked != {s["paragraph_support_idx"] for s in steps}:
        return "support_mismatch"
    return None


def hops(row):
    return len(row["question_decomposition"])


def sample(rows, size, name):
    """Proportional allocation by largest remainder, stable across Python versions."""
    counts = Counter(map(hops, rows))
    quota = {k: size * n // len(rows) for k, n in counts.items()}
    order = sorted(counts, key=lambda k: (-(size * counts[k] % len(rows)), k))
    for k in order[:size - sum(quota.values())]:
        quota[k] += 1

    def rank(row):
        return hashlib.sha256(f"{SEED}/{name}/{row['id']}".encode()).digest()

    selected = []
    for row in sorted(rows, key=rank):
        k = hops(row)
        if quota[k]:
            selected.append(row)
            quota[k] -= 1
    if len(selected) != size:
        raise ValueError(f"Недостаточно вопросов для {name}")
    return selected


def main():
    rows = load_data()
    examples = (DATA / "examples/musique.jsonl").read_text(encoding="utf-8")
    demo_ids = {json.loads(line)["id"] for line in examples.splitlines()}
    counts = Counter(row["id"] for row in rows)
    excluded = {}
    pool = []
    for row in rows:
        key = row["id"]
        reason = exclusion(row)
        if counts[key] > 1:
            reason = "duplicate_id"
        elif key in demo_ids:
            reason = "demo"
        if reason:
            excluded[key] = reason
        else:
            pool.append(row)

    pilot = sample(pool, 20, "pilot")
    pilot_ids = {row["id"] for row in pilot}
    test = sample([row for row in pool if row["id"] not in pilot_ids], 100, "test")
    review = sample(test, 40, "review")
    manifest = dict(source=URL, sha256=SHA256, seed=SEED, total=len(rows), excluded=excluded)
    print(f"Всего {len(rows)}, доступны {len(pool)}, исключены {len(rows) - len(pool)}")
    for name, split in [("pilot", pilot), ("test", test), ("review", review)]:
        manifest[name] = [row["id"] for row in split]
        print(name, dict(sorted(Counter(map(hops, split)).items())))
        if name == "review":
            continue
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as records, (
            OUT / f"{name}.requests.jsonl"
        ).open("w", encoding="utf-8") as requests:
            for row in split:
                print(json.dumps(row, ensure_ascii=False), file=records)
                for request in requests_for(row["question"], row["paragraphs"]):
                    print(json.dumps({"id": row["id"], **request}, ensure_ascii=False), file=requests)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
