import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
from threading import Event, Thread
from urllib.error import URLError
from urllib.request import Request, urlopen, urlretrieve

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MODELS = HERE / "models"
ARTIFACTS = HERE / "artifacts"
JOURNAL = ARTIFACTS / "requests.jsonl"
METRICS = ARTIFACTS / "metrics.json"
DATA_URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data"

MODEL = "Qwen/Qwen3-0.6B"
ENCODER = "intfloat/multilingual-e5-small"
VARIANTS = ("bf16", "q8_0", "q4_k_m")
K = 5
CTX_SIZE = 4096
MAX_NEW_TOKENS = 64
PORT = 8090
SERVER_URL = f"http://127.0.0.1:{PORT}"
REFUSAL = "нет данных"
JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_data_file(folder: Path, name: str):
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"{DATA_URL}/{name}", path)
    return load_json(path)


def load_journal(path: Path) -> list:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def parse_answer(raw: str):
    match = JSON_RE.search(raw)
    if match is None:
        return None, None
    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError:
        return None, None

    answer = parsed.get("answer")
    if not isinstance(answer, (str, int, float)) or isinstance(answer, bool):
        return None, None
    answer = str(answer).strip()
    if not answer:
        return None, None

    source = parsed.get("source")
    return answer, source if type(source) is int else None


def normalize(text: str) -> str:
    lowered = text.lower().replace("ё", "е")
    return "".join(char for char in lowered if char.isalnum())


def outcome(question: dict, answer) -> str:
    if answer is not None:
        normalized = normalize(answer)
        if normalize(REFUSAL) in normalized:
            return "refusal_wrong" if question["answerable"] else "refusal_correct"
        if question["answerable"] and any(
            normalize(ref) in normalized for ref in question["answers"]
        ):
            return "correct"
    return "fabricated"


def compute_metrics(journal: list, questions: dict, variant: str) -> dict:
    rows = [r for r in journal if r["variant"] == variant and not r["warmup"]]
    n = len(rows)
    n_answerable = sum(questions[r["id"]]["answerable"] for r in rows)
    n_unanswerable = n - n_answerable
    times = sorted(r["total_sec"] for r in rows)
    output_tokens = sum(r["output_tokens"] for r in rows)
    generation_time = sum(r["total_sec"] - r["ttft_sec"] for r in rows)
    counts = Counter(outcome(questions[r["id"]], r["answer"]) for r in rows)

    return {
        "n_requests": n,
        "ttft_mean": mean(r["ttft_sec"] for r in rows),
        "total_mean": mean(times),
        "total_p95": times[math.ceil(0.95 * n) - 1],
        "tokens_per_second": output_tokens / generation_time,
        "prompt_tokens_mean": mean(r["prompt_tokens"] for r in rows),
        "output_tokens_total": output_tokens,
        "refusal_rate": (counts["refusal_correct"] + counts["refusal_wrong"]) / n,
        "correct": counts["correct"] / n_answerable,
        "fabricated": counts["fabricated"] / n,
        "refusal_correct": counts["refusal_correct"] / n_unanswerable,
        "refusal_wrong": counts["refusal_wrong"] / n_answerable,
        "invalid": sum(r["answer"] is None for r in rows),
    }


def save_metrics(metadata: dict, journal: list, questions: list) -> None:
    q_by_id = {q["id"]: q for q in questions}
    metrics = {
        "model": MODEL,
        "encoder": ENCODER,
        "server": metadata["server"],
        "k": K,
        "ctx_size": CTX_SIZE,
        "n_questions": len(questions),
        "variants": {},
    }
    for variant in VARIANTS:
        entry = metadata["variants"][variant]
        metrics["variants"][variant] = {
            "file": entry["file"],
            "file_bytes": entry["file_bytes"],
            "rss_bytes": entry["rss_bytes"],
            **compute_metrics(journal, q_by_id, variant),
        }

    METRICS.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for variant, values in metrics["variants"].items():
        print(
            f"{variant:7s} | n={values['n_requests']} "
            f"| correct={values['correct']:.3f} "
            f"| TTFT={values['ttft_mean']:.3f} с "
            f"| p95={values['total_p95']:.3f} с "
            f"| {values['tokens_per_second']:.2f} токенов/с"
        )


def wait_for_server(process: subprocess.Popen, log_path: Path) -> None:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Сервер завершился с кодом {process.returncode}: {log_path}")
        try:
            with urlopen(f"{SERVER_URL}/health", timeout=1) as response:
                if response.status == 200 and process.poll() is None:
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Сервер не ответил на /health: {log_path}")


def complete(prompt: str):
    request = Request(
        f"{SERVER_URL}/completion",
        data=json.dumps({
            "prompt": prompt,
            "n_predict": MAX_NEW_TOKENS,
            "temperature": 0,
            "stream": True,
            "cache_prompt": False,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )

    parts = []
    first = None
    started = datetime.now().astimezone().isoformat()
    t0 = time.perf_counter()
    with urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(f"Ошибка llama-server: {event['error']}")
            text = event.get("content")
            if text:
                if first is None:
                    first = time.perf_counter() - t0
                parts.append(text)
        total = time.perf_counter() - t0

    if first is None:
        raise RuntimeError("llama-server завершил поток без текста")
    return started, first, total, "".join(parts)


def run_variant(server, weights, variant, prepared, count_tokens, journal_file):
    import psutil

    log_path = DATA / f"llama-server-{variant}.log"
    command = [
        server, "--model", str(weights), "--host", "127.0.0.1", "--port", str(PORT),
        "--ctx-size", str(CTX_SIZE), "--parallel", "1", "--cache-ram", "0",
    ]
    peak_rss = 0
    stop = Event()

    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        sampler = None
        try:
            wait_for_server(process, log_path)
            server_process = psutil.Process(process.pid)
            peak_rss = server_process.memory_info().rss

            def sample_rss():
                nonlocal peak_rss
                while not stop.wait(0.05):
                    try:
                        peak_rss = max(peak_rss, server_process.memory_info().rss)
                    except psutil.NoSuchProcess:
                        return

            sampler = Thread(target=sample_rss, daemon=True)
            sampler.start()
            for index, (ret, prompt, prompt_tokens) in enumerate([prepared[0], *prepared]):
                started, ttft, total, raw = complete(prompt)
                answer, source = parse_answer(raw)
                row = {
                    "variant": variant,
                    "id": ret["id"],
                    "warmup": index == 0,
                    "started": started,
                    "top": ret["top"],
                    "scores": ret["scores"],
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": count_tokens(raw),
                    "ttft_sec": ttft,
                    "total_sec": total,
                    "raw": raw,
                    "answer": answer,
                    "source": source,
                }
                journal_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        finally:
            stop.set()
            if sampler is not None:
                sampler.join()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    return {
        "file": weights.name,
        "file_bytes": weights.stat().st_size,
        "rss_bytes": peak_rss,
    }


def run_full(server_arg: str, folder: Path) -> None:
    server = shutil.which(server_arg)
    if server is None:
        raise SystemExit(f"Не найден llama-server: {server_arg}. Укажи путь через --server.")

    weights = {v: MODELS / f"qwen3-0.6b-{v}.gguf" for v in VARIANTS}
    for path in weights.values():
        if not path.is_file():
            raise SystemExit(f"Не найден файл весов: {path}")

    sys.path.insert(0, str(HERE.parent))
    from lab02.run import count_tokens
    from lab05 import run as lab05
    from transformers import AutoTokenizer

    version = subprocess.run(
        [server, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", check=True,
    ).stdout.strip()

    corpus = load_data_file(folder, "corpus.json")
    questions = sorted(load_data_file(folder, "questions.json"), key=lambda q: q["id"])
    chunks = lab05.split_chunks(corpus)
    retrieval = lab05.retrieve(chunks, questions, K)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    prepared = []
    for question, ret in zip(questions, retrieval["questions"]):
        context = [chunks[cid] for cid in ret["top"]]
        prompt = lab05.render(tokenizer, lab05.build_messages(question["question"], context))
        prepared.append((ret, prompt, count_tokens(prompt)))

    DATA.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    metadata = {"server": version, "variants": {}}
    pending_journal = DATA / "requests.pending.jsonl"

    with pending_journal.open("w", encoding="utf-8", newline="\n") as journal_file:
        for variant in VARIANTS:
            print(f"{variant}: прогрев и {len(questions)} вопросов", flush=True)
            metadata["variants"][variant] = run_variant(
                server, weights[variant], variant, prepared, count_tokens, journal_file
            )

    save_metrics(metadata, load_journal(pending_journal), questions)
    pending_journal.replace(JOURNAL)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение трёх форматов весов Qwen3")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("LAB_DATA") or DATA))
    parser.add_argument("--server", default=os.environ.get("LAB_SERVER") or "llama-server")
    parser.add_argument("--fast", action="store_true", help="пересчитать метрики по журналу")
    args = parser.parse_args()

    if args.fast:
        if not JOURNAL.is_file():
            raise SystemExit(f"Не найден журнал полного прогона: {JOURNAL}")
        if not METRICS.is_file():
            raise SystemExit(f"Нет служебных данных полного прогона: {METRICS}")
        questions = load_data_file(args.data, "questions.json")
        save_metrics(load_json(METRICS), load_journal(JOURNAL), questions)
    else:
        run_full(args.server, args.data)


if __name__ == "__main__":
    main()