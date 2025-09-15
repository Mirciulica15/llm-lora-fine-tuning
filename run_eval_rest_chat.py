import argparse
import asyncio
import json
import math
import re
import time
import uuid
from pathlib import Path

import httpx


def normalize(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "")).strip().lower()
    t = (
        t.replace("’", "'").replace("‘", "'")
        .replace("“", '"').replace("”", '"')
        .replace("–", "-").replace("—", "-")
    )
    return t


def contains_number(s: str) -> bool:
    return bool(re.search(r"\d", s or ""))


def score_item(answer: str, scoring: dict) -> tuple[float, dict]:
    ans = normalize(answer)
    mode = scoring.get("mode", "all")
    targets = [normalize(t) for t in scoring.get("targets", [])]
    details = {
        "mode": mode, "targets": targets, "matched": [],
        "unmatched": [], "min_count": scoring.get("min_count")
    }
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
        return (1.0 if len(matched) == len(targets)
                else 0.5 if len(matched) >= math.ceil(len(targets) / 2)
        else 0.0), details
    if mode == "any":
        min_count = scoring.get("min_count", 1)
        matched = [t for t in targets if t in ans]
        details["matched"] = matched
        details["unmatched"] = [t for t in targets if t not in matched]
        hit = len(matched)
        return (1.0 if hit >= min_count
                else 0.5 if hit >= max(1, math.ceil(min_count / 2))
        else 0.0), details
    return 0.0, details


async def ask_rest_chat(
        client: httpx.AsyncClient,
        host: str,
        question: str,
        conversation_id: str,
        sender_email: str,
) -> tuple[str, list]:
    payload = {
        "question": question,
        "conversation_id": conversation_id,
        "sender_email": sender_email,
    }
    r = await client.post(host.rstrip("/") + "/chat", json=payload)
    r.raise_for_status()
    data = r.json() or []
    # API returns a list of { "message": "...", "sources": [...] }
    messages = [item.get("message", "") for item in data if isinstance(item, dict)]
    sources = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("sources"), list):
            sources.extend(item["sources"])
    # Join messages so scoring sees a single string, similar to llama flow
    answer = "\n\n".join(m for m in messages if m)
    return answer, sources


async def run_eval_rest(
        host: str,
        dataset_path: str,
        out_prefix: str,
        concurrency: int,
        sender_email: str,
        conversation_id: str | None,
):
    items = [json.loads(l) for l in Path(dataset_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    sem = asyncio.Semaphore(concurrency)
    results = []
    started = time.time()
    conv_id = conversation_id or str(uuid.uuid4())

    async with httpx.AsyncClient(timeout=120.0) as client:
        async def one(i, item):
            q = item["question"]
            async with sem:
                try:
                    ans, srcs = await ask_rest_chat(client, host, q, conv_id, sender_email)
                except Exception as e:
                    ans, srcs = (f"[ERROR calling REST /chat: {e}]", [])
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
                "api_sources": srcs,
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
        "temperature": None,
        "top_p": None,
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

    # CSV summary
    import csv
    with open(f"{out_prefix}.csv", "w", encoding="utf-8", newline="") as cf:
        w = csv.writer(cf)
        w.writerow(["id", "type", "pages", "score", "matched", "unmatched", "question", "gold", "answer"])
        for r in results:
            w.writerow([
                r["id"], r.get("type"),
                ";".join(str(p) for p in (r.get("pages") or [])),
                r["score"],
                "|".join(r.get("matched") or []),
                "|".join(r.get("unmatched") or []),
                r["question"], r.get("gold"), r["answer"]
            ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, help="Base URL of the REST API, e.g. http://10.115.9.249:9000")
    ap.add_argument("--dataset", required=True, help="Path to eval_dataset.jsonl")
    ap.add_argument("--out-prefix", required=True, help="Prefix for .json and .csv outputs")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--sender-email", default="mircea.talu@accesa.eu")
    ap.add_argument("--conversation-id", default=None, help="If omitted, a UUID is generated per run")
    args = ap.parse_args()

    asyncio.run(run_eval_rest(
        host=args.host,
        dataset_path=args.dataset,
        out_prefix=args.out_prefix,
        concurrency=args.concurrency,
        sender_email=args.sender_email,
        conversation_id=args.conversation_id,
    ))
