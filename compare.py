"""Compare paired MuSiQue responses for the pilot or the held-out experiment."""

import argparse
import hashlib
import json
import random
from statistics import mean

from pilot import ROOT, SETTINGS, STRATEGIES, evaluate, jobs_for, load_split
from prepare import SEED, hops


def load_run(folder, rows, few_shot):
    records = {}
    with (folder / "responses.jsonl").open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            key = item["id"], item["method"]
            if key in records:
                raise ValueError(f"Дубликат {key}")
            records[key] = item

    sources = {row["id"]: row for row in rows}
    for (_, question_id, method), payload in jobs_for(rows, [2 if few_shot else 0]):
        key = question_id, method
        if key not in records:
            raise ValueError(f"Прогон {folder} не завершён, отсутствует {key}")
        digest = hashlib.sha256(payload).hexdigest()
        item = records[key]
        if item["request_sha256"] != digest or item["settings"] != SETTINGS:
            raise ValueError(f"Изменились параметры или промпт {key}")
        expected = evaluate(sources[question_id], method, item["raw"], digest)
        if expected != item:
            raise ValueError(f"Сохранённая оценка не соответствует ответу {key}")
    if len(records) != len(rows) * len(STRATEGIES):
        raise ValueError("Лишние записи в журнале")
    return records


def summary(group):
    values = [mean(r["scores"][metric] for r in group)
              for metric in ("em", "f1", "precision", "recall", "complete")]
    errors = sum("format_error" in r for r in group)
    refusals = sum("prediction" in r and r["prediction"]["answer"] is None for r in group)
    cells = [f"{value:.1%}" for value in values]
    return " | ".join(cells + [str(errors), str(refusals)])


def interval(differences):
    # Each difference is computed within a question before resampling.
    rng = random.Random(SEED)
    n = len(differences)
    estimates = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(10000))
    return f"[{100 * estimates[249]:+.2f}, {100 * estimates[9749]:+.2f}]"


def paired(label, before, after):
    changes = [b["scores"]["em"] - a["scores"]["em"] for a, b in zip(before, after)]
    deltas = [b["scores"]["f1"] - a["scores"]["f1"] for a, b in zip(before, after)]
    valid = [(a, b) for a, b in zip(before, after) if "format_error" not in a and "format_error" not in b]
    clean = "—"
    if valid:
        clean = " → ".join(f"{mean(r['scores']['f1'] for r in group):.1%}" for group in zip(*valid))
    return (f"| {label} | {mean(deltas)*100:+.2f} | {interval(deltas)} | "
            f"{changes.count(1)} | {changes.count(-1)} | {len(valid)} | {clean} |")


def answer_cell(item):
    answer = item.get("format_error") or item["prediction"]["answer"] or "отказ"
    return answer.replace("|", "&#124;").replace("\n", " ")


def overlap_report(rows, runs):
    pilot_steps = {step["id"] for row in load_split("pilot") for step in row["question_decomposition"]}
    independent = [row["id"] for row in rows
                   if all(step["id"] not in pilot_steps for step in row["question_decomposition"])]
    lines = ["", "## Проверка пересечений с пилотом", "",
             f"У {len(rows) - len(independent)} вопросов есть общий с пилотом ID подзапроса. "
             f"Ниже приведён дополнительный расчёт на {len(independent)} вопросах без таких совпадений. "
             "Основная таблица включает всю исходную выборку.", "",
             "| Метод | F1 без примеров | F1 с двумя примерами |", "|---|---:|---:|"]
    for method in STRATEGIES:
        values = [mean(run[qid, method]["scores"]["f1"] for qid in independent) for run in runs.values()]
        lines.append(f"| {method} | {values[0]:.1%} | {values[1]:.1%} |")
    return lines


def factorial_report(groups):
    # Keep all six outputs for a question together when resampling.
    effects = {}
    for method in STRATEGIES:
        pairs = zip(groups[method, 0], groups[method, 2])
        effects[method] = [b["scores"]["f1"] - a["scores"]["f1"] for a, b in pairs]
    average = [mean(question) for question in zip(*effects.values())]
    lines = ["", "## Совместное влияние инструкции и примеров", "",
             "Для каждого вопроса считаем изменение F1 при добавлении двух примеров. "
             "Средний эффект даёт всем трём методам одинаковый вес. Взаимодействие показывает, "
             "насколько изменение F1 у метода отличается от изменения у прямого ответа. "
             "При бутстрэпе все шесть ответов на вопрос остаются вместе.", "",
             "| Сравнение | Δ, п. п. | 95% ДИ, п. п. |", "|---|---:|---:|",
             f"| Средний эффект двух примеров | {mean(average)*100:+.2f} | {interval(average)} |"]
    for method in ("decompose", "evidence_first"):
        differences = [a - b for a, b in zip(effects[method], effects["direct"])]
        lines.append(f"| {method} относительно direct | {mean(differences)*100:+.2f} | {interval(differences)} |")
    return lines


def support_report(groups):
    lines = ["", "## Совпадение ответа и источников", "",
             "Числа показывают, как часто совпадают текст ответа и набор опорных ID. "
             "Полное покрытие допускает дополнительные ссылки. EM = 0 включает перефразировки. "
             "Нарушения формата и явные отказы выделены в основной таблице и исключены здесь.", "",
             "| Метод | Примеров | Ответов | EM = 1, все ID | EM = 1, не все ID | EM = 0, все ID | EM = 0, не все ID |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for (method, shots), group in groups.items():
        scores = [r["scores"] for r in group if r.get("prediction", {}).get("answer") is not None]
        pairs = [(score["em"], score["complete"]) for score in scores]
        cells = [str(pairs.count(pair)) for pair in [(1, 1), (1, 0), (0, 1), (0, 0)]]
        lines.append(f"| {method} | {shots} | {len(scores)} | " + " | ".join(cells) + " |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Сравнить основной прогон")
    args = parser.parse_args()
    split = "test" if args.test else "pilot"
    folder = ROOT / "results" / split
    rows = load_split(split)
    runs = {0: load_run(folder, rows, False), 2: load_run(folder / "two_shot", rows, True)}
    groups = {(method, shots): [run[row["id"], method] for row in rows]
              for method in STRATEGIES for shots, run in runs.items()}
    title = "Основной эксперимент" if args.test else "Пилот"
    lines = [
        f"# MuSiQue-Ans · {title}", "",
        f"Модель `{SETTINGS['model']}`, {len(rows)} вопросов. Два синтетических примера одинаковы для трёх методов.",
        "Ошибки формата получают нули. Столбец отказов учитывает только корректный JSON с `answer: null`. "
        "Покрытие ID отражает совпадение ссылок с разметкой. Достаточность фактов проверяется отдельно.", "",
        "| Метод | Примеров | EM | F1 | Precision ID | Recall ID | Все опорные ID | Ошибки формата | Отказы |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (method, shots), group in groups.items():
        lines.append(f"| {method} | {shots} | {summary(group)} |")

    lines.extend(["", "## Парное сравнение", "",
                  "Разность считается от первого условия ко второму. Переходы по EM и изменение F1 рассчитаны на всех вопросах. "
                  "Последние два столбца учитывают только пары с корректным форматом в обоих запусках. "
                  "Состав этих пар зависит от сравнения.", "",
                  f"95%-е интервалы для Δ F1 получены парным бутстрэпом по вопросам, 10 000 повторов, seed {SEED}. "
                  "Интервалы приведены для каждого сравнения отдельно, без поправки на множественность.", "",
                  "| Сравнение | Δ F1, п. п. | 95% ДИ, п. п. | EM 0 → 1 | EM 1 → 0 | Пар | F1 на парах |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for method in STRATEGIES:
        lines.append(paired(f"{method}, 0 → 2", groups[method, 0], groups[method, 2]))
    for shots in runs:
        for method in ("decompose", "evidence_first"):
            lines.append(paired(f"direct → {method}, {shots} прим.", groups["direct", shots], groups[method, shots]))
    lines.append("")
    for shots, run in runs.items():
        cost = sum(item["raw"]["usage"]["cost"] for item in run.values())
        lines.append(f"- {shots} примеров — ${cost:.6f}")
    print("\n".join(lines))
    lines.extend(["", "## Token F1 по числу шагов", "",
                  "| Шагов | Вопросов | Метод | Без примеров | Два примера |",
                  "|---:|---:|---|---:|---:|"])
    for depth in sorted(set(map(hops, rows))):
        ids = [row["id"] for row in rows if hops(row) == depth]
        for method in STRATEGIES:
            values = [mean(run[qid, method]["scores"]["f1"] for qid in ids) for run in runs.values()]
            lines.append(f"| {depth} | {len(ids)} | {method} | {values[0]:.1%} | {values[1]:.1%} |")
    if args.test:
        lines.extend(factorial_report(groups))
        lines.extend(support_report(groups))
        lines.extend(overlap_report(rows, runs))
    lines.extend(["", "## Ответы", ""])
    for i, row in enumerate(rows, 1):
        lines.extend([f"### {i}. {row['question']}", "",
                      f"ID `{row['id']}`. Эталон — {row['answer']}.", "",
                      "| Метод | Без примеров | Два примера |", "|---|---|---|"])
        for method in STRATEGIES:
            cells = [answer_cell(run[row["id"], method]) for run in runs.values()]
            lines.append(f"| {method} | {cells[0]} | {cells[1]} |")
        lines.append("")
    (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
