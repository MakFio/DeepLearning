import argparse
import csv
import json
import os
import random
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
ADAPTER = ARTIFACTS / "adapter"

MODEL = "Qwen/Qwen3-0.6B"                      # чат-модель, режим размышлений выключаем
DATASET = "mteb/GeoreviewClassification"
SEED = 0
CLASSES = [1, 2, 3, 4, 5]                      # звезды; label в наборе = звезды - 1
PER_CLASS = 1000                               # обучающих примеров на класс
N_TEST, N_TEST_FAST = 1000, 24                 # первые примеры test в исходном порядке
MAX_NEW_TOKENS = 3                             # жадная генерация, не больше трех токенов
MODES = ["zero_shot", "few_shot", "adapter"]

SYSTEM = ("Ты оцениваешь отзывы об организациях с Яндекс Карт. "
          "По тексту отзыва определи оценку, которую поставил автор, по шкале от 1 до 5: "
          "1 — очень плохо, 2 — плохо, 3 — средне, 4 — хорошо, 5 — отлично. "
          "Ответь одной цифрой от 1 до 5 без пояснений.")
USER = "Отзыв: {text}\n\nОценка автора (одна цифра от 1 до 5):"

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = torch.float32


# ---------------------------------------------------------------- данные

def load_data(path=None):
    """Набор с Hugging Face или из папки save_to_disk (--data или переменная LAB_DATA)."""
    path = path or os.environ.get("LAB_DATA")
    return load_from_disk(path) if path else load_dataset(DATASET)


def train_examples(ds, per_class=PER_CLASS):
    """По per_class примеров на класс из train с фиксированным seed, порядок перемешан."""
    shuffled = ds["train"].shuffle(seed=SEED)
    counts = {c: 0 for c in CLASSES}
    out = []
    for text, label in zip(shuffled["text"], shuffled["label"]):
        stars = label + 1
        if counts[stars] < per_class:
            out.append({"text": text, "label": stars})
            counts[stars] += 1
        if len(out) == per_class * len(CLASSES):
            break
    random.Random(SEED).shuffle(out)           # иначе в конце эпохи остались бы только поздно набранные классы
    return out


def few_shot_examples(ds):
    """Первый встреченный пример каждого класса в перемешанном validation, по возрастанию оценки."""
    shuffled = ds["validation"].shuffle(seed=SEED)
    found = {}
    for text, label in zip(shuffled["text"], shuffled["label"]):
        found.setdefault(label + 1, text)      # берем только первое вхождение класса
        if len(found) == len(CLASSES):
            break
    return [{"text": found[c], "label": c} for c in CLASSES]


def test_examples(ds, n):
    """Первые n примеров test в исходном порядке."""
    part = ds["test"].select(range(n))
    return [{"idx": i, "text": t, "label": l + 1} for i, (t, l) in enumerate(zip(part["text"], part["label"]))]


# ---------------------------------------------------------------- промпт и разбор ответа

def build_messages(text, shots=()):
    """Один промпт для всех режимов: система, примеры как прошлые реплики, отзыв."""
    messages = [{"role": "system", "content": SYSTEM}]
    for s in shots:                            # few-shot: отзыв от пользователя, цифра от ассистента
        messages.append({"role": "user", "content": USER.format(text=s["text"])})
        messages.append({"role": "assistant", "content": str(s["label"])})
    messages.append({"role": "user", "content": USER.format(text=text)})
    return messages


def render(tokenizer, messages):
    """Текст по шаблону чата Qwen3 с открытой репликой ассистента, без размышлений."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def parse_stars(raw):
    """Первая цифра 1–5 в ответе или None, если цифры нет."""
    m = re.search(r"[1-5]", raw)
    return int(m.group()) if m else None


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(DEVICE).eval()
    return tokenizer, model


@torch.no_grad()
def answer(tokenizer, model, prompt):
    """Жадная генерация до трех токенов, возвращает сырой ответ и длину промпта."""
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         temperature=None, top_p=None, top_k=None,  # гасим сэмплинг из generation_config
                         pad_token_id=tokenizer.pad_token_id)
    n = enc["input_ids"].shape[1]
    return tokenizer.decode(out[0, n:], skip_special_tokens=True).strip(), n


# ---------------------------------------------------------------- метрики

def scores(labels, preds):
    """Точность, F1 по классам и макро-F1, ошибка в звездах по ответам с цифрой, число ответов без цифры."""
    n = len(labels)
    acc = sum(p == y for y, p in zip(labels, preds)) / n
    f1 = {}
    for c in CLASSES:
        tp = sum(y == c and p == c for y, p in zip(labels, preds))
        fp = sum(y != c and p == c for y, p in zip(labels, preds))
        fn = sum(y == c and p != c for y, p in zip(labels, preds))
        f1[str(c)] = round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0
    valid = [(y, p) for y, p in zip(labels, preds) if p is not None]
    mae = sum(abs(y - p) for y, p in valid) / len(valid) if valid else None
    return {"accuracy": round(acc, 4),
            "f1_macro": round(sum(f1.values()) / len(CLASSES), 4),
            "f1_per_class": f1,
            "mae_stars": round(mae, 4) if valid else None,
            "invalid": n - len(valid)}


def reset_memory():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb():
    """Пиковая память видеокарты в ГБ; на mps и cpu счетчика пика нет, пишем null."""
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEVICE == "cuda" else None


def run_mode(tokenizer, model, test, shots):
    """Прогон одного режима по тестовой выборке: предсказания, сырые ответы и метрики."""
    reset_memory()
    preds, raws, lengths = [], [], []
    start = time.perf_counter()
    for ex in test:
        raw, n = answer(tokenizer, model, render(tokenizer, build_messages(ex["text"], shots)))
        raws.append(raw)
        preds.append(parse_stars(raw))
        lengths.append(n)
    seconds = time.perf_counter() - start
    m = scores([ex["label"] for ex in test], preds)
    m["sec_per_example"] = round(seconds / len(test), 4)
    m["prompt_tokens"] = round(sum(lengths) / len(lengths), 1)  # средняя длина промпта в токенах
    m["peak_memory_gb"] = peak_memory_gb()
    return preds, raws, m


def dump(name, obj):
    (ARTIFACTS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    ap.add_argument("--data", default=None, help="папка набора после save_to_disk")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    torch.manual_seed(SEED)

    ds = load_data(args.data)
    test = test_examples(ds, N_TEST_FAST if args.fast else N_TEST)
    shots = few_shot_examples(ds)
    class_counts = {str(c): sum(ex["label"] == c for ex in test) for c in CLASSES}
    print("устройство", DEVICE, "| тест", len(test), "| классы", class_counts)

    tokenizer, model = load_model()
    has_adapter = (ADAPTER / "adapter_config.json").exists()
    results = {}
    for mode in MODES:
        if mode == "adapter":
            if not has_adapter:
                break
            from peft import PeftModel           # peft нужен только для этого режима
            model = PeftModel.from_pretrained(model, ADAPTER).to(DEVICE).eval()
        preds, raws, m = run_mode(tokenizer, model, test, shots if mode == "few_shot" else ())
        results[mode] = (preds, raws, m)
        print(mode, {k: m[k] for k in ("accuracy", "f1_macro", "mae_stars", "invalid", "sec_per_example")})

    modes = list(results)
    with open(ARTIFACTS / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "label"] + modes + [f"raw_{m}" for m in modes])
        for i, ex in enumerate(test):
            row = [ex["idx"], ex["label"]]
            row += ["" if results[m][0][i] is None else results[m][0][i] for m in modes]
            row += [results[m][1][i] for m in modes]
            w.writerow(row)

    metrics = {"model": MODEL, "dataset": DATASET, "n_test": len(test), "fast": args.fast, "device": DEVICE,
               "class_counts": class_counts, "few_shot_examples": shots,
               "modes": {m: results[m][2] for m in modes}}
    if not has_adapter:
        metrics["note"] = "нет lab04/artifacts/adapter/: адаптер не обучен, прогнаны только zero_shot и few_shot"
    dump("metrics.json", metrics)
    print("готово:", ARTIFACTS)


if __name__ == "__main__":
    main()
