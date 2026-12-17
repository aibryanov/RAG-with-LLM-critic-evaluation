"""Export anonymized answers for checks on the preselected 40 questions."""

import json
import random

from compare import load_run
from pilot import OUT, ROOT, STRATEGIES, load_split
from prepare import SEED


def main():
    rows = load_split("test")
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    review_ids = set(manifest["review"])
    if len(review_ids) != 40 or not review_ids.issubset(manifest["test"]):
        raise ValueError("Проверьте ID ручной выборки")
    folder = ROOT / "results/test"
    runs = {0: load_run(folder, rows, False), 2: load_run(folder / "two_shot", rows, True)}
    rng = random.Random(SEED)
    mapping = {}
    lines = [
        "# Слепая проверка обоснований", "",
        "У каждого вопроса шесть ответов в перемешанном порядке. Сначала сверьте каждый факт с указанными "
        "абзацами, затем проверьте, достаточны ли факты для ответа. Учитывайте альтернативные доказательства. "
        "При отсутствии нужного звена в самих документах отметьте проблему исходных данных отдельно.", "",
        "Возможные ошибки — пропуск факта, неверное прочтение, неверная ссылка, ошибка соединения фактов. "
        "У одного ответа может быть несколько ошибок. Отказы и нарушения формата выделены отдельно.", "",
    ]
    for row in rows:
        qid = row["id"]
        if qid not in review_ids:
            continue
        lines.extend([f"## {row['question']}", "", f"ID `{qid}`", "",
                      "<details><summary>Исходные фрагменты</summary>", ""])
        for p in row["paragraphs"]:
            lines.extend([f"**[{p['idx']}] {p['title']}**", "", p["paragraph_text"], ""])
        lines.extend(["</details>", ""])
        variants = [(method, shots) for method in STRATEGIES for shots in runs]
        rng.shuffle(variants)
        mapping[qid] = {}
        for label, (method, shots) in zip("ABCDEF", variants):
            mapping[qid][label] = {"method": method, "shots": shots}
            record = runs[shots][qid, method]
            if "format_error" in record:
                lines.extend([f"### {label} · нарушение формата", ""])
                continue
            prediction = record["prediction"]
            lines.extend([f"### {label} · {prediction['answer'] or 'отказ'}", ""])
            for fact in prediction["facts"]:
                lines.append(f"- {fact['fact']} {fact['ids']}")
            lines.append("")
        lines.extend(["<details><summary>Эталон для сверки после проверки источников</summary>", ""])
        for i, step in enumerate(row["question_decomposition"], 1):
            lines.append(f"{i}. {step['question']} — {step['answer']} [{step['paragraph_support_idx']}]")
        lines.extend(["", "</details>", ""])
    (folder / "review.md").write_text("\n".join(lines), encoding="utf-8")
    (folder / "review_key.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    print(f"Подготовлено {len(mapping)} вопросов для проверки.")


if __name__ == "__main__":
    main()
