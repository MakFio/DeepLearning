import argparse
import csv
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DATA = HERE / "data"
DATA_URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data"

MODEL = "Qwen/Qwen3-0.6B"                       # чат-модель, режим размышлений выключаем
ENCODER = "intfloat/multilingual-e5-small"      # энкодер для поиска, как в lab02
K = 5                                           # число ближайших фрагментов
MAX_WORDS = 120                                 # порог склейки соседних блоков
MAX_NEW_TOKENS = 64                             # жадная генерация, не больше 64 токенов
N_FAST = 10                                     # число вопросов в режиме --fast

REFUSAL = "нет данных"
VERDICT_YES = "да"
VERDICT_NO = "нет"
JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)     # первый JSON-объект в ответе модели
COLUMNS = [
    "id", "answerable", "no_search", "rag", "rag_source", "verdict", "rag_verified",
    "raw_no_search", "raw_rag", "raw_verifier",
]

SYSTEM_RULES = (
    "Ты отвечаешь на вопросы по материалам курса. "
    "Отвечай кратко и строго одной строкой JSON без пояснений: "
    '{"answer": "...", "source": номер}. '
    'Если ответа нет в приведенных фрагментах или ты не знаешь ответ, пиши {"answer": "нет данных", "source": null}. '
)
SYSTEM = {
    "no_search": SYSTEM_RULES + "Фрагменты не приведены, поле source всегда null.",        # инструкция прогона без поиска
    "rag": SYSTEM_RULES + "Номер фрагмента, из которого взят ответ, ставь в поле source.",  # инструкция поиска и проверки
}

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = torch.float32                           # расчеты в float32

_CACHE = {}                                     # модели и токенизаторы грузим один раз


# ---------------------------------------------------------------- данные

def load_data(path=None):
    """Загружает corpus.json и questions.json из --data/LAB_DATA или скачивает в lab05/data/."""
    folder = Path(path or os.environ.get("LAB_DATA") or DATA)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("corpus.json", "questions.json"):
        target = folder / name
        if not target.exists():
            urllib.request.urlretrieve(f"{DATA_URL}/{name}", target)  # скачиваем при первом запуске
    corpus = json.loads((folder / "corpus.json").read_text(encoding="utf-8"))
    questions = json.loads((folder / "questions.json").read_text(encoding="utf-8"))
    return corpus, sorted(questions, key=lambda q: q["id"])


def dump(name: str, obj) -> None:
    """Сохраняет JSON-артефакт в lab05/artifacts/."""
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(rows: list) -> None:
    """Сохраняет lab05/artifacts/answers.csv строго по контракту колонок."""
    ARTIFACTS.mkdir(exist_ok=True)
    with open(ARTIFACTS / "answers.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def squeeze(text: str) -> str:
    """Удаляет все пробелы и переводы строк для сравнения подстрок."""
    return "".join(text.split())


# ---------------------------------------------------------------- шаг 1: фрагменты

def split_chunks(corpus: dict) -> list:
    """Разбивает документы корпуса на фрагменты по пустым строкам с учетом заголовков #."""
    chunks = []
    for doc in corpus["documents"]:
        name = doc["doc"]
        heading = ""
        buf = []
        buf_words = 0

        def flush():
            nonlocal buf, buf_words
            if buf:
                chunks.append({"id": len(chunks), "doc": name, "heading": heading, "text": "\n\n".join(buf)})
                buf, buf_words = [], 0

        for raw_block in re.split(r"\n\s*\n", doc["text"]):
            block = raw_block.strip()
            if not block:
                continue
            if block.startswith("#"):
                flush()                                               # новый заголовок закрывает текущий фрагмент
                heading = block.lstrip("#").strip()
                continue
            words = len(block.split())
            if words > MAX_WORDS:
                flush()
                chunks.append({"id": len(chunks), "doc": name, "heading": heading, "text": block})
                continue
            if buf and buf_words + words > MAX_WORDS:
                flush()
            buf.append(block)
            buf_words += words
        flush()
    return chunks


# ---------------------------------------------------------------- шаг 2: поиск

def e5_vectors(texts: list, prefix: str):
    """Векторы multilingual-e5-small: префикс query:/passage:, среднее по маске, до 512 токенов."""
    if "e5" not in _CACHE:
        _CACHE["e5"] = (AutoTokenizer.from_pretrained(ENCODER), AutoModel.from_pretrained(ENCODER).to(DEVICE).eval())
    tok, model = _CACHE["e5"]
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            batch = tok([prefix + t for t in texts[i:i + 16]], padding=True, truncation=True,
                        max_length=512, return_tensors="pt").to(DEVICE)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            vecs.append((hidden * mask).sum(1) / mask.sum(1))         # среднее по маске внимания
    return torch.cat(vecs)


def retrieve(chunks: list, questions: list, k: int = K) -> dict:
    """Находит k ближайших фрагментов для каждого вопроса и считает hit_rate."""
    passages = [f"{c['heading']}\n{c['text']}" if c["heading"] else c["text"] for c in chunks]
    c_vecs = F.normalize(e5_vectors(passages, "passage: "), dim=-1)
    q_vecs = F.normalize(e5_vectors([q["question"] for q in questions], "query: "), dim=-1)
    sim = q_vecs @ c_vecs.T                                           # косинусная близость [вопросы, фрагменты]

    items, hits = [], []
    for i, q in enumerate(questions):
        vals, idxs = sim[i].topk(k)
        top = idxs.tolist()
        scores = [round(float(v), 4) for v in vals.tolist()]
        if q["answerable"]:
            ev = squeeze(q["evidence"])
            hit = any(ev in squeeze(chunks[cid]["text"]) for cid in top)
            hits.append(hit)
        else:
            hit = None                                                # для вопросов без ответа hit равен null
        items.append({"id": q["id"], "top": top, "scores": scores, "hit": hit})

    hit_rate = round(sum(hits) / len(hits), 4) if hits else 0.0
    return {"encoder": ENCODER, "k": k, "questions": items, "hit_rate": hit_rate}


# ---------------------------------------------------------------- шаг 3: промпт и разбор

def load_model():
    """Загружает токенизатор и модель Qwen/Qwen3-0.6B один раз."""
    if "qwen" not in _CACHE:
        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(DEVICE).eval()
        _CACHE["qwen"] = (tok, model)
    return _CACHE["qwen"]


def count_tokens(tokenizer, text: str) -> int:
    """Число токенов Qwen3 в тексте (без служебных токенов)."""
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def build_messages(question: str, context_chunks=None) -> list:
    """Собирает сообщения для прогона без поиска, с поиском или проверки."""
    system = SYSTEM["rag"] if context_chunks else SYSTEM["no_search"]   # своя инструкция для каждого прогона
    if context_chunks:
        parts = [f"[{i}] {c['heading']}\n{c['text']}" if c["heading"] else f"[{i}] {c['text']}"
                 for i, c in enumerate(context_chunks, 1)]
        user = "Фрагменты:\n" + "\n\n".join(parts) + f"\n\nВопрос: {question}"
    else:
        user = f"Вопрос: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render(tokenizer, messages: list) -> str:
    """Собирает промпт по шаблону чата Qwen3 с выключенным режимом размышлений."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def generate(tokenizer, model, prompt: str):
    """Жадная генерация до MAX_NEW_TOKENS, возвращает сырой ответ, число токенов промпта и время."""
    n_tok = count_tokens(tokenizer, prompt)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    t0 = time.perf_counter()
    out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         temperature=None, top_p=None, top_k=None,    # гасим сэмплинг из generation_config
                         pad_token_id=tokenizer.pad_token_id)
    dt = time.perf_counter() - t0
    raw = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return raw, n_tok, dt


def parse_json(raw: str):
    """Разбирает первый JSON в ответе: возвращает (answer, source)."""
    m = JSON_RE.search(raw)
    if m is None:
        return "", None
    try:
        parsed = json.loads(m.group())
    except json.JSONDecodeError:
        return "", None
    ans = parsed.get("answer")
    if not isinstance(ans, (str, int, float)) or isinstance(ans, bool):
        return "", None
    src = parsed.get("source")
    if isinstance(src, bool):
        src = None
    elif isinstance(src, str) and src.strip().isdigit():
        src = int(src.strip())
    elif not isinstance(src, int):
        src = None
    return str(ans).strip(), src


# ---------------------------------------------------------------- шаг 4: проверка

def normalize(text: str) -> str:
    """Нижний регистр, ё -> е, только буквы и цифры."""
    lowered = text.lower().replace("ё", "е")
    return "".join(ch for ch in lowered if ch.isalnum())


def is_refusal(answer: str) -> bool:
    """Отказ, если после нормализации содержит «нетданных»."""
    return normalize(REFUSAL) in normalize(answer)


def same_answer(first: str, second: str) -> bool:
    """Ответы совпадают, если после нормализации один входит в другой как подстрока."""
    a, b = normalize(first), normalize(second)
    return bool(a) and bool(b) and (a in b or b in a)


def verify(tokenizer, model, question: str, rag_answer: str, rag_source, top_chunks: list):
    """Повторный вызов на одном фрагменте; возвращает (verdict, raw_verifier, prompt_tokens, seconds)."""
    if not rag_answer or is_refusal(rag_answer):
        return "", "", 0, 0.0                                         # отказы и неразобранные не проверяем
    if rag_source is None or not (1 <= rag_source <= len(top_chunks)):
        return VERDICT_NO, "", 0, 0.0                                 # некорректный номер без вызова модели
    prompt = render(tokenizer, build_messages(question, [top_chunks[rag_source - 1]]))
    raw_ver, n_tok, dt = generate(tokenizer, model, prompt)
    second, _ = parse_json(raw_ver)
    agreed = bool(second) and not is_refusal(second) and same_answer(rag_answer, second)
    return (VERDICT_YES if agreed else VERDICT_NO), raw_ver, n_tok, dt


# ---------------------------------------------------------------- шаг 5: метрики

def outcome(question: dict, answer: str) -> str:
    """Исход ответа: correct, fabricated, refusal_correct или refusal_wrong."""
    if answer.strip() and is_refusal(answer):
        return "refusal_correct" if not question["answerable"] else "refusal_wrong"
    norm = normalize(answer)
    if answer.strip() and question["answerable"] and any(normalize(ref) in norm for ref in question["answers"]):
        return "correct"
    return "fabricated"


def compute_metrics(rows: list, questions: dict, mode: str, prompt_tokens: float, sec_per_q: float) -> dict:
    """Считает четыре доли, invalid, prompt_tokens и sec_per_question для одного прогона."""
    outs = [outcome(questions[r["id"]], r[mode]) for r in rows]
    n_ans = sum(1 for r in rows if questions[r["id"]]["answerable"])
    n_unans = len(rows) - n_ans
    return {
        "correct": round(outs.count("correct") / n_ans, 4),
        "fabricated": round(outs.count("fabricated") / len(rows), 4),
        "refusal_correct": round(outs.count("refusal_correct") / n_unans, 4),
        "refusal_wrong": round(outs.count("refusal_wrong") / n_ans, 4),
        "invalid": sum(1 for r in rows if not r[mode].strip()),
        "prompt_tokens": round(prompt_tokens, 1),
        "sec_per_question": round(sec_per_q, 3),
    }


def compute_verifier_metrics(rows: list, questions: dict) -> dict:
    """Считает checked, flagged, precision и recall проверки."""
    checked, flagged, fabricated, flagged_fab = 0, 0, 0, 0
    for r in rows:
        if not r["verdict"]:
            continue
        checked += 1
        is_fab = outcome(questions[r["id"]], r["rag"]) == "fabricated"
        fabricated += is_fab
        if r["verdict"] == VERDICT_NO:
            flagged += 1
            flagged_fab += is_fab
    return {
        "checked": checked,
        "flagged": flagged,
        "precision": round(flagged_fab / flagged, 4) if flagged else 0.0,
        "recall": round(flagged_fab / fabricated, 4) if fabricated else 0.0,
    }


# ---------------------------------------------------------------- запуск

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    ap.add_argument("--data", default=None, help="папка с corpus.json и questions.json")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    corpus, all_questions = load_data(args.data)
    questions = all_questions[:N_FAST] if args.fast else all_questions
    q_by_id = {q["id"]: q for q in questions}

    chunks = split_chunks(corpus)
    dump("chunks.json", chunks)
    retrieval = retrieve(chunks, questions)
    dump("retrieval.json", retrieval)

    tok, model = load_model()
    rows = []
    tok_ns, sec_ns = 0, 0.0
    tok_rag, sec_rag = 0, 0.0
    tok_ver, sec_ver = 0, 0.0

    for q, ret in zip(questions, retrieval["questions"]):
        top_chunks = [chunks[cid] for cid in ret["top"]]

        raw_ns, t_ns, s_ns = generate(tok, model, render(tok, build_messages(q["question"])))
        ans_ns, _ = parse_json(raw_ns)
        tok_ns += t_ns
        sec_ns += s_ns

        raw_rag, t_rag, s_rag = generate(tok, model, render(tok, build_messages(q["question"], top_chunks)))
        ans_rag, src_rag = parse_json(raw_rag)
        tok_rag += t_rag
        sec_rag += s_rag

        verdict, raw_ver, t_ver, s_ver = verify(tok, model, q["question"], ans_rag, src_rag, top_chunks)
        tok_ver += t_ver
        sec_ver += s_ver
        ans_ver = REFUSAL if verdict == VERDICT_NO else ans_rag

        rows.append({
            "id": q["id"],
            "answerable": int(q["answerable"]),
            "no_search": ans_ns,
            "rag": ans_rag,
            "rag_source": "" if src_rag is None else src_rag,
            "verdict": verdict,
            "rag_verified": ans_ver,
            "raw_no_search": raw_ns,
            "raw_rag": raw_rag,
            "raw_verifier": raw_ver,
        })

    save_csv(rows)
    n = len(questions)
    metrics = {
        "model": MODEL,
        "encoder": ENCODER,
        "fast": args.fast,
        "k": K,
        "n_questions": n,
        "n_unanswerable": sum(1 for q in questions if not q["answerable"]),
        "n_chunks": len(chunks),
        "modes": {
            "no_search": compute_metrics(rows, q_by_id, "no_search", tok_ns / n, sec_ns / n),
            "rag": compute_metrics(rows, q_by_id, "rag", tok_rag / n, sec_rag / n),
            "rag_verified": compute_metrics(rows, q_by_id, "rag_verified", (tok_rag + tok_ver) / n, (sec_rag + sec_ver) / n),
        },
        "verifier": compute_verifier_metrics(rows, q_by_id),
    }
    dump("metrics.json", metrics)

    print(f"режим: {'fast' if args.fast else 'full'} | фрагментов: {len(chunks)} | hit_rate@{K}: {retrieval['hit_rate']}")
    for name, m in metrics["modes"].items():
        print(f"{name:12s} | correct={m['correct']:.3f} fab={m['fabricated']:.3f} "
              f"ref_ok={m['refusal_correct']:.3f} ref_bad={m['refusal_wrong']:.3f} "
              f"inv={m['invalid']} tok={m['prompt_tokens']} sec={m['sec_per_question']}")
    v = metrics["verifier"]
    print(f"verifier     | checked={v['checked']} flagged={v['flagged']} "
          f"precision={v['precision']:.3f} recall={v['recall']:.3f}")


if __name__ == "__main__":
    main()
