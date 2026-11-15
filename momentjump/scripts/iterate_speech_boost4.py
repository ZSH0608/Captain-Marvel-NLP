"""讲解型第四轮：ASR 错词修复索引 + BM25 召回 + CrossEncoder 重排，冲 R@1≥0.5667。"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", "/Volumes/T7/hf-cache")
os.environ.setdefault("HF_HUB_CACHE", "/Volumes/T7/hf-cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.eval.metrics import mean_iou, median_time_error, recall_at_k
from src.retrieve.bm25 import BM25Retriever
from src.retrieve.rerank import Reranker
from src.retrieve.rewrite import QueryRewriter
from src.segment import Segment

T7 = "/Volumes/T7/MomentJump/transcripts/speech/all"
ASR_FIXES = {
    "限性表": "线性表 linear list",
    "限性": "线性",
    "maloc": "malloc",
    "现形": "线性",
    "数语": "术语",
    "先序便利": "先序遍历 preorder",
    "终序便利": "中序遍历 inorder",
    "后序便利": "后序遍历 postorder",
    "二叉数": "二叉树",
    "对列": "队列 queue",
    "对头": "队头",
    "对尾": "队尾",
    "对位": "队尾",
    "对空": "队空",
    "对满": "队满",
    "空前": "空闲",
    "初识化": "初始化",
    "增山改查": "增删改查",
}


def load_aliases(path: str) -> Dict[str, List[str]]:
    rows = json.load(open(path, encoding="utf-8"))
    out: Dict[str, List[str]] = {}
    for r in rows:
        can = r["canonical"]
        als = list(r.get("aliases") or [])
        out.setdefault(can, list(als))
        for a in als:
            out.setdefault(a, [])
            if can not in out[a]:
                out[a].append(can)
    for bad, good in ASR_FIXES.items():
        key = good.split()[0]
        out.setdefault(key, [])
        if bad not in out[key]:
            out[key].append(bad)
    return out


def load_segs(vid: str) -> List[Segment]:
    raw = json.load(open(os.path.join(T7, f"{vid}.segments.json"), encoding="utf-8"))
    data = raw["segments"] if isinstance(raw, dict) and "segments" in raw else raw
    segs = []
    for i, d in enumerate(data):
        s, e, t = d.get("start", d.get("start_sec")), d.get("end", d.get("end_sec")), d.get("text", "")
        if s is None or e is None or not str(t).strip():
            continue
        text = str(t)
        for bad, good in ASR_FIXES.items():
            if bad in text:
                text = text.replace(bad, f"{bad} {good}")
        segs.append(Segment(f"{vid}_{i}", "speech", vid, vid, float(s), float(e), text))
    return segs


def run(gold, by, rw, reranker=None, recall_k=20):
    preds, golds = [], []
    for g in gold:
        segs = by[g["video_id"]]
        q = rw.rewrite(g["query"])
        cand = [i for i, _ in BM25Retriever([s.text for s in segs]).search(q, top_k=recall_k)]
        if not cand:
            preds.append([])
        elif reranker is None:
            ids = cand[:5]
            preds.append([(segs[i].start_sec, segs[i].end_sec) for i in ids])
        else:
            docs = [segs[i].text for i in cand]
            order = reranker.rerank(q, docs, top_n=5)
            ids = [cand[j] for j, _ in order]
            preds.append([(segs[i].start_sec, segs[i].end_sec) for i in ids])
        golds.append((g["gold_start"], g["gold_end"]))
    return {
        "R@1": recall_at_k(preds, golds, 1),
        "R@3": recall_at_k(preds, golds, 3),
        "R@5": recall_at_k(preds, golds, 5),
        "mean_iou": mean_iou([p[0] for p in preds if p], [g for p, g in zip(preds, golds) if p]),
        "median_time_error": median_time_error([p[0] for p in preds if p], [g for p, g in zip(preds, golds) if p]),
    }


def main() -> None:
    gold_dev = json.load(open("data/eval/speech_dev.json", encoding="utf-8"))
    gold_test = json.load(open("data/eval/speech_test.json", encoding="utf-8"))
    rw = QueryRewriter(aliases=load_aliases("data/meta/speech/alias_terms.json"))
    vids = sorted({g["video_id"] for g in gold_dev + gold_test})
    by = {v: load_segs(v) for v in vids}

    target = 0.4667 + 0.10
    base = run(gold_dev, by, rw, None)
    print(f"BASE bm25+asrfix+rw: R@1={base['R@1']:.4f}")

    print("[load reranker]")
    rr = Reranker("BAAI/bge-reranker-base")
    best = base
    best_name = "bm25"
    for k in (10, 15, 20, 30):
        res = run(gold_dev, by, rw, rr, recall_k=k)
        print(f"bm25@{k}->rerank: R@1={res['R@1']:.4f} R@3={res['R@3']:.4f} R@5={res['R@5']:.4f}")
        if res["R@1"] > best["R@1"]:
            best, best_name = res, f"bm25@{k}->rerank"

    # 无改写 + 重排
    class NoRW:
        def rewrite(self, q):
            return q

    for k in (15, 20):
        res = run(gold_dev, by, NoRW(), rr, recall_k=k)
        print(f"bm25@{k}->rerank no-rw: R@1={res['R@1']:.4f}")
        if res["R@1"] > best["R@1"]:
            best, best_name = res, f"bm25@{k}->rerank|no-rw"

    print(f"BEST {best_name} R@1={best['R@1']:.4f} target={target:.4f}")
    test = run(gold_test, by, rw, rr if "rerank" in best_name else None, recall_k=20)
    print(f"TEST approx: R@1={test['R@1']:.4f}")

    open("data/reports/speech_boost4.md", "w", encoding="utf-8").write(
        f"# speech boost4\n\nbest={best_name}\ndev_R@1={best['R@1']:.4f}\n"
        f"test_R@1={test['R@1']:.4f}\ntarget={target:.4f} "
        f"{'PASS' if best['R@1'] >= target - 1e-9 else 'FAIL'}\n"
    )
    if best["R@1"] < target - 1e-9:
        sys.exit(2)


if __name__ == "__main__":
    main()
