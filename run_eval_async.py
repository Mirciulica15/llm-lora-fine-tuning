import argparse
import asyncio
import json
import math
import re
import time
from pathlib import Path

import httpx


def normalize(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "")).strip().lower()
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    return t


def contains_number(s: str) -> bool:
    return bool(re.search(r"\d", s or ""))


def score_item(answer: str, scoring: dict) -> tuple[float, dict]:
    ans = normalize(answer)
    mode = scoring.get("mode", "all")
    targets = [normalize(t) for t in scoring.get("targets", [])]
    details = {"mode": mode, "targets": targets, "matched": [], "unmatched": [], "min_count": scoring.get("min_count")}
    if mode == "negative":
        phrases = targets or ["not specified"]
        ok_phrase = any(p in ans for p in phrases)
        forbid_numbers = scoring.get("forbid_numbers", False)
        cond_nums = (not forbid_numbers) or (forbid_numbers and not contains_number(ans))
        details["matched"] = [p for p in phrases if p in ans]
        details["unmatched"] = [p for p in phrases if p not in ans]
        details["forbid_numbers"] = forbid_numbers
        details["has_numbers"] = contains_number(ans)
        return (1.0 if (ok_phrase and cond_nums) else 0.0), details
    if mode == "all":
        matched = [t for t in targets if t in ans]
        details["matched"] = matched
        details["unmatched"] = [t for t in targets if t not in matched]
        return (1.0 if len(matched) == len(targets) else 0.5 if len(matched) >= math.ceil(
            len(targets) / 2) else 0.0), details
    if mode == "any":
        min_count = scoring.get("min_count", 1)
        matched = [t for t in targets if t in ans]
        details["matched"] = matched
        details["unmatched"] = [t for t in targets if t not in matched]
        hit = len(matched)
        return (1.0 if hit >= min_count else 0.5 if hit >= max(1, math.ceil(min_count / 2)) else 0.0), details
    return 0.0, details


def wrap_gemma_chat(question: str) -> str:
    return f"<start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n"


async def ask_llama_completion(client: httpx.AsyncClient, host: str, prompt: str,
                               temperature: float, top_p: float, max_new_tokens: int = 128) -> str:
    payload = {
        "prompt": prompt,
        "n_predict": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stop": ["<end_of_turn>"],
        "cache_prompt": True
    }
    r = await client.post(host.rstrip("/") + "/completion", json=payload)
    r.raise_for_status()
    data = r.json()
    return (data or {}).get("content", "")


async def run_eval(host: str, dataset_path: str, out_prefix: str,
                   temperature: float, top_p: float, concurrency: int, max_new_tokens: int):
    items = [json.loads(l) for l in Path(dataset_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    sem = asyncio.Semaphore(concurrency)
    results = []
    started = time.time()

    async with httpx.AsyncClient(timeout=120.0) as client:
        async def one(i, item):
            q = item["question"]
            prompt = wrap_gemma_chat(q)
            async with sem:
                try:
                    ans = await ask_llama_completion(client, host, prompt, temperature, top_p, max_new_tokens)
                except Exception as e:
                    ans = f"[ERROR calling llama-server: {e}]"
            score, details = score_item(ans, item.get("scoring", {}))
            results.append({
                "id": item.get("id", i),
                "question": q,
                "answer": ans,
                "score": score,
                "matched": details.get("matched", []),
                "unmatched": details.get("unmatched", []),
                "mode": details.get("mode"),
                "min_count": details.get("min_count"),
                "type": item.get("type"),
                "pages": item.get("pages"),
                "gold": item.get("gold"),
            })

        await asyncio.gather(*[one(i, it) for i, it in enumerate(items, 1)])

    elapsed = time.time() - started
    total = len(results)
    total_score = sum(r["score"] for r in results)
    avg = round(total_score / total, 3) if total else 0.0
    n_full = sum(1 for r in results if r["score"] >= 0.999)
    n_half = sum(1 for r in results if 0.25 <= r["score"] < 0.999)
    n_zero = sum(1 for r in results if r["score"] < 0.25)

    out = {
        "host": host,
        "temperature": temperature,
        "top_p": top_p,
        "concurrency": concurrency,
        "dataset": dataset_path,
        "elapsed_sec": round(elapsed, 2),
        "summary": {
            "total": total, "total_score": round(total_score, 3), "avg": avg,
            "full": n_full, "half": n_half, "zero": n_zero
        },
        "results": results
    }
    Path(f"{out_prefix}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    import csv
    with open(f"{out_prefix}.csv", "w", encoding="utf-8", newline="") as cf:
        w = csv.writer(cf)
        w.writerow(["id", "type", "pages", "score", "matched", "unmatched", "question", "gold", "answer"])
        for r in results:
            w.writerow([r["id"], r.get("type"), ";".join(str(p) for p in (r.get("pages") or [])),
                        r["score"], "|".join(r.get("matched") or []), "|".join(r.get("unmatched") or []),
                        r["question"], r.get("gold"), r["answer"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, help="http://10.115.9.249:8081 (llama-server)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=128)
    args = ap.parse_args()
    asyncio.run(
        run_eval(args.host, args.dataset, args.out_prefix, args.temp, args.top_p, args.concurrency, args.max_new))
