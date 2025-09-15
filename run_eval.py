import csv
import json
import math
import os
import re
import time
from datetime import datetime
from pathlib import Path

import httpx


def normalize(text: str) -> str:
    # Lowercase, collapse whitespace, strip
    t = re.sub(r'\s+', ' ', (text or '')).strip().lower()
    # Normalize certain punctuation variants
    t = t.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"').replace('–', '-').replace('—', '-')
    return t


def contains_number(s: str) -> bool:
    return bool(re.search(r'\d', s or ''))


def score_item(answer: str, scoring: dict) -> tuple[float, dict]:
    ans = normalize(answer)
    mode = scoring.get("mode", "all")
    targets = [normalize(t) for t in scoring.get("targets", [])]
    matched = []
    details = {"mode": mode, "targets": targets, "matched": [], "unmatched": [], "min_count": scoring.get("min_count")}

    if mode == "negative":
        phrases = targets or ["not specified"]
        ok_phrase = any(p in ans for p in phrases)
        forbid_numbers = scoring.get("forbid_numbers", False)
        cond_nums = (not forbid_numbers) or (forbid_numbers and not contains_number(ans))
        score = 1.0 if (ok_phrase and cond_nums) else 0.0
        details["matched"] = [p for p in phrases if p in ans]
        details["unmatched"] = [p for p in phrases if p not in ans]
        details["forbid_numbers"] = forbid_numbers
        details["has_numbers"] = contains_number(ans)
        return score, details

    if mode == "all":
        for t in targets:
            if t in ans:
                matched.append(t)
        details["matched"] = matched
        details["unmatched"] = [t for t in targets if t not in matched]
        if len(matched) == len(targets):
            return 1.0, details
        elif len(matched) >= math.ceil(len(targets) / 2):
            return 0.5, details
        else:
            return 0.0, details

    if mode == "any":
        min_count = scoring.get("min_count", 1)
        hit = 0
        for t in targets:
            if t in ans:
                matched.append(t)
                hit += 1
        details["matched"] = matched
        details["unmatched"] = [t for t in targets if t not in matched]
        if hit >= min_count:
            return 1.0, details
        elif hit >= max(1, math.ceil(min_count / 2)):
            return 0.5, details
        else:
            return 0.0, details

    # Fallback
    return 0.0, details


def ask_ollama_chat(host: str, model: str, prompt: str, keep_alive: str, temperature: float, top_p: float,
                    timeout: float = 120.0) -> str:
    url = host.rstrip('/') + "/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": temperature, "top_p": top_p}
    }
    with httpx.Client(timeout=timeout) as client:
        r = client.post(url, json=payload)
        r.raise_for_status()
        data = r.json()
        msg = (data or {}).get("message", {})
        content = msg.get("content", "")
        return content


def ask_llama_server_chat(host: str, prompt: str,
                          temperature: float, top_p: float, timeout: float = 120.0) -> str:
    wrapped = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    payload = {
        "prompt": wrapped,
        "n_predict": 128,
        "temperature": temperature,
        "top_p": top_p,
        "stop": ["<end_of_turn>"]
    }
    with httpx.Client(timeout=timeout) as client:
        r = client.post(host.rstrip('/') + "/completion", json=payload)
        r.raise_for_status()
        return (r.json() or {}).get("content", "")


def run_eval(args):
    host = args.host or os.getenv("OLLAMA_HOST", "http://10.115.9.249:8080")
    model = args.model or os.getenv("MODEL_NAME", "gemma3")
    keep_alive = args.keep_alive
    temperature = args.temperature
    top_p = args.top_p
    dataset_path = Path(args.dataset)
    out_prefix = Path(args.out_prefix or f"eval_{model.replace(':', '_')}")
    out_prefix_parent = Path(args.out_dir or ".")
    out_prefix_parent.mkdir(parents=True, exist_ok=True)

    # Load dataset
    items = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    results = []
    start = time.time()

    for i, item in enumerate(items, 1):
        q = item["question"]
        try:
            answer = ask_llama_server_chat(host, q, temperature, top_p)
        except Exception as e:
            answer = f"[ERROR calling Ollama: {e}]"
        score, details = score_item(answer, item["scoring"])
        results.append({
            "id": item["id"],
            "type": item.get("type"),
            "pages": item.get("pages"),
            "question": q,
            "gold": item.get("gold"),
            "answer": answer,
            "score": score,
            "matched": details.get("matched", []),
            "unmatched": details.get("unmatched", []),
            "mode": details.get("mode"),
            "min_count": details.get("min_count"),
        })
        print(f"[{i:02d}/{len(items)}] {item['id']}: score={score}")

    elapsed = time.time() - start
    # Aggregate summary
    total = len(results)
    total_score = sum(r["score"] for r in results)
    avg = round(total_score / total, 3) if total else 0.0
    n_full = sum(1 for r in results if r["score"] >= 0.999)
    n_half = sum(1 for r in results if 0.25 <= r["score"] < 0.999)
    n_zero = sum(1 for r in results if r["score"] < 0.25)

    # Save JSON
    json_path = out_prefix_parent / f"{out_prefix.name}_results.json"
    with json_path.open("w", encoding="utf-8") as jf:
        json.dump({
            "host": host,
            "model": model,
            "temperature": temperature,
            "top_p": top_p,
            "keep_alive": keep_alive,
            "dataset": str(dataset_path),
            "started_at": datetime.now().isoformat() + "Z",
            "elapsed_sec": round(elapsed, 2),
            "summary": {
                "total": total,
                "total_score": round(total_score, 3),
                "avg": avg,
                "full": n_full,
                "half": n_half,
                "zero": n_zero
            },
            "results": results
        }, jf, ensure_ascii=False, indent=2)

    # Save CSV
    csv_path = out_prefix_parent / f"{out_prefix.name}_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(["id", "type", "pages", "score", "matched", "unmatched", "question", "gold", "answer"])
        for r in results:
            writer.writerow([
                r["id"], r.get("type"), ";".join(str(p) for p in (r.get("pages") or [])),
                r["score"],
                "|".join(r.get("matched") or []),
                "|".join(r.get("unmatched") or []),
                r["question"], r.get("gold"), r.get("answer")
            ])

    # Save Markdown summary
    md_path = out_prefix_parent / f"{out_prefix.name}_report.md"
    with md_path.open("w", encoding="utf-8") as mf:
        mf.write(f"# Eval Report — {model}\n\n")
        mf.write(f"- **Host**: {host}\n")
        mf.write(f"- **Dataset**: {dataset_path}\n")
        mf.write(f"- **Temperature**: {temperature}, **Top_p**: {top_p}, **Keep-alive**: {keep_alive}\n")
        mf.write(f"- **Elapsed**: {round(elapsed, 2)} sec\n\n")
        mf.write(f"## Summary\n")
        mf.write(
            f"- Items: {total}\n- Total Score: {round(total_score, 3)}\n- Average: {avg}\n- Full: {n_full}\n- Half: {n_half}\n- Zero: {n_zero}\n\n")
        mf.write("## Per-Item Results\n\n")
        for r in results:
            mf.write(f"### {r['id']} — score {r['score']}\n")
            mf.write(f"- Pages: {r.get('pages')}\n")
            mf.write(f"- Mode: {r.get('mode')}  Min count: {r.get('min_count')}\n")
            mf.write(f"- Matched: {', '.join(r.get('matched') or [])}\n")
            mf.write(f"- Unmatched: {', '.join(r.get('unmatched') or [])}\n")
            mf.write(f"- **Question**: {r['question']}\n")
            mf.write(f"- **Gold**: {r.get('gold')}\n")
            # Truncate very long answers for readability
            ans = r.get("answer") or ""
            if len(ans) > 1200:
                ans = ans[:1200] + "..."
            mf.write(f"- **Answer**: {ans}\n\n")

    print(f"\nSaved:\n- {json_path}\n- {csv_path}\n- {md_path}\n")
