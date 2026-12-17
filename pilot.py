"""Generate and score MuSiQue answers. Only --run sends API requests."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import string
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from prepare import OUT
from prompts import STRATEGIES, requests_for

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "pilot"
API = "https://openrouter.ai/api/v1/chat/completions"
SETTINGS = {
    "model": "qwen/qwen3.8-flash",
    "temperature": 0,
    "max_tokens": 1024,
    "reasoning": {"enabled": False},
    "response_format": {"type": "json_object"},
    "provider": {"max_price": {"prompt": 0.15, "completion": 0.47}},
}


def api_key():
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    path = ROOT / ".env"
    if not key and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "OPENROUTER_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("Задайте OPENROUTER_API_KEY в окружении или в .env")
    return key


def generate(payload, key):
    request = Request(API, data=payload, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
    })
    try:
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
    except HTTPError as exc:
        try:
            message = json.load(exc)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = "Ошибка запроса"
        detail = str(message).replace(key, "[redacted]")[:180]
        raise SystemExit(f"OpenRouter HTTP {exc.code}. {detail}") from None
    except (URLError, TimeoutError, ValueError, OSError) as exc:
        raise SystemExit(f"Сбой запроса ({type(exc).__name__}). Проверьте расход перед повтором.") from None
    if not isinstance(result, dict) or result.get("error") or not result.get("choices"):
        raise SystemExit("OpenRouter не вернул генерацию. Проверьте журнал запросов.")
    return result


def parse_response(choice):
    if choice.get("finish_reason") != "stop":
        raise ValueError(f"finish_reason={choice.get('finish_reason')}")
    result = json.loads(choice["message"]["content"])
    if not isinstance(result, dict) or set(result) != {"answer", "facts"}:
        raise ValueError("Expected answer and facts")
    answer, facts = result["answer"], result["facts"]
    if answer is not None and (not isinstance(answer, str) or not answer.strip()):
        raise ValueError("Invalid answer")
    if not isinstance(facts, list) or (answer is not None and not facts):
        raise ValueError("Missing facts")
    for item in facts:
        if not isinstance(item, dict) or set(item) != {"fact", "ids"}:
            raise ValueError("Invalid fact fields")
        if not isinstance(item["fact"], str) or not item["fact"].strip():
            raise ValueError("Empty fact")
        ids = item["ids"]
        if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
            raise ValueError("Invalid citation format")
    return result


def tokens(text):
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def scores(row, prediction):
    answer = prediction["answer"]
    em = f1 = 0
    if answer is not None:
        pred = tokens(answer)
        for reference in [row["answer"], *row["answer_aliases"]]:
            gold = tokens(reference)
            overlap = sum((Counter(pred) & Counter(gold)).values())
            em = max(em, int(pred == gold))
            total = len(pred) + len(gold)
            f1 = max(f1, 2 * overlap / total if total else 1)
    cited = {i for fact in prediction["facts"] for i in fact["ids"]}
    support = {p["idx"] for p in row["paragraphs"] if p["is_supporting"]}
    hits = len(cited & support)
    return dict(em=em, f1=f1, precision=hits / len(cited) if cited else 0,
                recall=hits / len(support), complete=int(support <= cited))


def evaluate(row, method, raw, digest):
    record = dict(id=row["id"], method=method, request_sha256=digest,
                  settings=SETTINGS, raw=raw)
    try:
        prediction = parse_response(raw["choices"][0])
    except (KeyError, TypeError, ValueError) as exc:
        record["format_error"] = str(exc)
        prediction = {"answer": None, "facts": []}
    else:
        record["prediction"] = prediction
    record["scores"] = scores(row, prediction)
    return record


def summarize(records):
    for method in STRATEGIES:
        group = [r for r in records if r["method"] == method]
        if not group:
            continue
        errors = sum("format_error" in r for r in group)
        refused = sum("prediction" in r and r["prediction"]["answer"] is None for r in group)
        metrics = {k: round(mean(r["scores"][k] for r in group), 3) for k in group[0]["scores"]}
        print(method, len(group), metrics, f"ошибок формата {errors}, отказов {refused}")


def load_split(split):
    rows = list(map(json.loads, (OUT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()))
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    ids = [row["id"] for row in rows]
    if ids != manifest[split] or len(set(ids)) != {"pilot": 20, "test": 100}[split]:
        raise SystemExit("Состав выборки изменён. Повторите python3 prepare.py")
    if set(manifest["pilot"]) & set(manifest["test"]):
        raise SystemExit("Пересечение пилота и теста")
    return rows


def payload_for(request):
    payload = dict(SETTINGS, messages=request["messages"])
    return json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()


def jobs_for(rows, modes):
    for row in rows:
        for shots in modes:
            for request in requests_for(row["question"], row["paragraphs"], shots == 2):
                payload = payload_for(request)
                yield (shots, row["id"], request["method"]), payload


def run_experiment(rows, key, modes, destination, workers):
    sources = {r["id"]: r for r in rows}
    jobs = dict(jobs_for(rows, modes))
    records = {}
    logs = {}
    cost = 0
    with ExitStack() as stack:
        for shots in modes:
            folder = destination / "two_shot" if shots else destination
            folder.mkdir(parents=True, exist_ok=True)
            log = stack.enter_context((folder / "responses.jsonl").open("a+", encoding="utf-8"))
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
            logs[shots] = log
            log.seek(0)
            for line in log:
                record = json.loads(line)
                index = shots, record["id"], record["method"]
                if index in records:
                    raise SystemExit(f"Дубликат в журнале {index}")
                if index in jobs and record["request_sha256"] != hashlib.sha256(jobs[index]).hexdigest():
                    raise SystemExit(f"Изменён запрос {index}. Проверьте конфигурацию.")
                records[index] = record
                charge = record["raw"].get("usage", {}).get("cost")
                if charge is None:
                    raise SystemExit("В журнале отсутствует стоимость. Проверьте расход OpenRouter.")
                cost += charge

        pending = [index for index in jobs if index not in records]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        for start in range(0, len(pending), workers):
            if cost >= 1:
                raise SystemExit("Достигнут порог расходов $1.")
            batch = pending[start:start + workers]
            futures = {pool.submit(generate, jobs[index], key): index for index in batch}
            failures = []
            for future in as_completed(futures):
                index = futures[future]
                shots, question_id, method = index
                try:
                    raw = future.result()
                except SystemExit as exc:
                    failures.append(f"{index}: {exc}")
                    continue
                digest = hashlib.sha256(jobs[index]).hexdigest()
                record = evaluate(sources[question_id], method, raw, digest)
                print(json.dumps(record, ensure_ascii=False), file=logs[shots], flush=True)
                records[index] = record
                charge = raw.get("usage", {}).get("cost")
                if charge is None:
                    failures.append(f"{index}: ответ сохранён без стоимости")
                else:
                    cost += charge
            print(f"Сохранено {len(records)} ответов, расход ${cost:.6f}", flush=True)
            if failures:
                raise SystemExit("\n".join(failures))
            if destination == RESULTS and len(records) == 3 and any(
                "format_error" in r for r in records.values()
            ):
                raise SystemExit("Ошибка формата на первом вопросе. Проверьте журнал.")
    for shots in modes:
        print(f"Примеров: {shots}")
        summarize([records[index] for index in jobs if index[0] == shots])


def run(rows, key, few_shot=False):
    run_experiment(rows, key, [2 if few_shot else 0], RESULTS, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Отправить запросы в OpenRouter")
    parser.add_argument("--limit", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--few-shot", action="store_true", help="Добавить два примера в пилоте")
    mode.add_argument("--test", action="store_true", help="Все шесть условий основного опыта")
    args = parser.parse_args()
    split = "test" if args.test else "pilot"
    rows = load_split(split)
    if args.limit is not None and not 1 <= args.limit <= len(rows):
        parser.error(f"--limit должен быть в диапазоне от 1 до {len(rows)}")
    modes = [0, 2] if args.test else [2 if args.few_shot else 0]
    if 2 in modes:
        with (OUT / f"{split}.two_shot.requests.jsonl").open("w", encoding="utf-8") as file:
            for row in rows:
                for request in requests_for(row["question"], row["paragraphs"], True):
                    print(json.dumps({"id": row["id"], **request}, ensure_ascii=False), file=file)
    rows = rows[:args.limit]
    if args.run:
        if args.test:
            run_experiment(rows, api_key(), modes, ROOT / "results/test", 12)
        else:
            run(rows, api_key(), args.few_shot)
    else:
        lengths = [len(msg["content"]) for _, payload in jobs_for(rows, modes)
                   for msg in json.loads(payload)["messages"]]
        print(SETTINGS["model"], len(rows) * len(STRATEGIES) * len(modes),
              "запросов,", sum(lengths), "символов.")
        print("Для отправки добавьте --run.")


if __name__ == "__main__":
    main()
