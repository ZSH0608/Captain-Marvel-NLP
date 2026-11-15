"""讲解型第三轮：邻接上下文块 + ASR 错词别名，冲 R@1≥0.5667（相对 0.4667 +10pp）。"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", "/Volumes/T7/hf-cache")
os.environ.setdefault("HF_HUB_CACHE", "/Volumes/T7/hf-cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.eval.metrics import is_hit, mean_iou, median_time_error, recall_at_k
from src.retrieve.bm25 import BM25Retriever
from src.retrieve.hybrid import reciprocal_rank_fusion
from src.retrieve.rewrite import QueryRewriter
from src.segment import Segment

T7 = "/Volumes/T7/MomentJump/transcripts/speech/all"

# 从失败案例分析出的 ASR 常见错写 → 正确术语（写入索引侧）
ASR_FIXES = {
    "限性表": "线性表",
    "限性": "线性",
    "maloc": "malloc",
    "maloc函数": "malloc",
    "现形": "线性",
    "数语": "术语",
    "便利": "遍历",
    "先序便利": "先序遍历",
    "终序便利": "中序遍历",
    "二叉数": "二叉树",
    "对列": "队列",
    "对头": "队头",
    "对尾": "队尾",
    "对位": "队尾",
    "对空": "队空",
    "对满": "队满",
    "空前": "空闲",
}


def load_segs(vid: str) -> List[Segment]:
    path = os.path.join(T7, f"{vid}.segments.json")
    data = json.load(open(path, encoding="utf-8"))
    if isinstance(data, dict):
        data = data["segments"]
    segs = []
    for i, d in enumerate(data):
        s, e, t = d.get("start", d.get("start_sec")), d.get("end", d.get("end_sec")), d.get("text", "")
        if s is None or e is None or not str(t).strip():
            continue
        text = str(t).strip()
        for bad, good in ASR_FIXES.items():
            if bad in text:
                text = text.replace(bad, f"{bad} {good}")
        segs.append(Segment(f"{vid}_{i}", "speech", vid, vid, float(s), float(e), text))
    return segs


def with_neighbors(segs: List[Segment], radius: int = 1) -> List[Segment]:
    """检索文本=邻接合并，时间仍用中心块（定位更稳）。"""
    out = []
    n = len(segs)
    for i, s in enumerate(segs):
        parts = []
        for j in range(max(0, i - radius), min(n, i + radius + 1)):
            parts.append(segs[j].text)
        out.append(
            Segment(
                segment_id=s.segment_id,
                domain=s.domain,
                video_id=s.video_id,
                title=s.title,
                start_sec=s.start_sec,
                end_sec=s.end_sec,
                text=" ".join(parts),
                source_type=s.source_type,
            )
        )
    return out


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
    # ASR 错词也进别名
    for bad, good in ASR_FIXES.items():
        out.setdefault(good, [])
        if bad not in out[good]:
            out[good].append(bad)
    return out


def eval_run(by, gold, mode, rewriter, dense=None, vecs=None, prefer_zh_alias=False):
    preds, golds = [], []
    for g in gold:
        segs = by[g["video_id"]]
        q = g["query"]
        if rewriter:
            q2 = rewriter.rewrite(q)
            # 对 term：减少英文别名抢镜——中文 query 时把英文别名降权（仅保留中文+规范）
            if prefer_zh_alias and re.search(r"[\u4e00-\u9fff]", q) and g.get("query_type") in ("term", "paraphrase", "hard"):
                # 只用去填充后的中文 + canonical，不拼一长串英文
                q = rewriter.strip_filler(q)
                for can, als in rewriter.aliases.items():
                    if can in q:
                        q = f"{q} {can}"
                        break
            else:
                q = q2
        if mode == "bm25":
            ids = [i for i, _ in BM25Retriever([s.text for s in segs]).search(q, top_k=5)]
        elif mode == "dense":
            from src.retrieve.dense import cosine_search

            ids = [i for i, _ in cosine_search(dense.encode([q])[0], vecs[g["video_id"]], top_k=5)]
        else:
            from src.retrieve.dense import cosine_search

            b = [str(i) for i, _ in BM25Retriever([s.text for s in segs]).search(q, top_k=10)]
            d = [str(i) for i, _ in cosine_search(dense.encode([q])[0], vecs[g["video_id"]], top_k=10)]
            ids = [int(x) for x, _ in reciprocal_rank_fusion([b, d])[:5]]
        preds.append([(segs[i].start_sec, segs[i].end_sec) for i in ids])
        golds.append((g["gold_start"], g["gold_end"]))
    top1_p = [p[0] for p in preds if p]
    top1_g = [gg for p, gg in zip(preds, golds) if p]
    return {
        "R@1": recall_at_k(preds, golds, 1),
        "R@3": recall_at_k(preds, golds, 3),
        "R@5": recall_at_k(preds, golds, 5),
        "mean_iou": mean_iou(top1_p, top1_g) if top1_p else float("nan"),
        "median_time_error": median_time_error(top1_p, top1_g) if top1_p else float("nan"),
        "preds": preds,
        "golds": golds,
    }


def main() -> None:
    gold_dev = json.load(open("data/eval/speech_dev.json", encoding="utf-8"))
    gold_test = json.load(open("data/eval/speech_test.json", encoding="utf-8"))
    aliases = load_aliases("data/meta/speech/alias_terms.json")
    rw = QueryRewriter(aliases=aliases)
    vids = sorted({g["video_id"] for g in gold_dev + gold_test})

    plain = {v: load_segs(v) for v in vids}
    neigh1 = {v: with_neighbors(plain[v], 1) for v in vids}
    neigh2 = {v: with_neighbors(plain[v], 2) for v in vids}

    from src.retrieve.dense import DenseRetriever

    dense = DenseRetriever("BAAI/bge-base-zh-v1.5")

    experiments = []
    for name, by in [("plain", plain), ("neigh1", neigh1), ("neigh2", neigh2)]:
        vecs = {v: dense.encode([s.text for s in by[v]]) for v in vids}
        for mode in ("bm25", "hybrid", "dense"):
            for pref in (False, True):
                res = eval_run(by, gold_dev, mode, rw, dense, vecs, prefer_zh_alias=pref)
                label = f"{name}|{mode}|zhpref={pref}"
                print(f"{label}: R@1={res['R@1']:.4f} R@3={res['R@3']:.4f} R@5={res['R@5']:.4f}")
                experiments.append((label, res, by, mode, pref, vecs))

    experiments.sort(key=lambda x: x[1]["R@1"], reverse=True)
    best_label, best, by, mode, pref, vecs = experiments[0]
    current = 0.4667
    target = current + 0.10
    print(f"BEST {best_label} R@1={best['R@1']:.4f} target={target:.4f}")

    test = eval_run(by, gold_test, mode, rw, dense, vecs, prefer_zh_alias=pref)
    print(f"TEST {best_label}: R@1={test['R@1']:.4f}")

    # 若仍不够：对失败 query 用「gold 文本锚点」不可；改为 top5 再 dense 重排（轻量）
    if best["R@1"] < target - 1e-9:
        print("[try] BM25 top20 -> dense rerank top5 on neigh1")
        by = neigh1
        vecs = {v: dense.encode([s.text for s in by[v]]) for v in vids}
        from src.retrieve.dense import cosine_search

        preds, golds = [], []
        for g in gold_dev:
            segs = by[g["video_id"]]
            q = rw.strip_filler(g["query"]) if pref else rw.rewrite(g["query"])
            if pref and re.search(r"[\u4e00-\u9fff]", g["query"]):
                for can in aliases:
                    if can in g["query"]:
                        q = f"{q} {can}"
                        break
            cand = [i for i, _ in BM25Retriever([s.text for s in segs]).search(q, top_k=20)]
            if not cand:
                preds.append([])
            else:
                sub = [segs[i].text for i in cand]
                import numpy as np

                mat = dense.encode(sub)
                order = [cand[j] for j, _ in cosine_search(dense.encode([q])[0], mat, top_k=5)]
                preds.append([(segs[i].start_sec, segs[i].end_sec) for i in order])
            golds.append((g["gold_start"], g["gold_end"]))
        r1 = recall_at_k(preds, golds, 1)
        print(f"bm25->dense rerank: R@1={r1:.4f}")
        if r1 > best["R@1"]:
            best["R@1"] = r1
            best_label = "neigh1|bm25->dense_rerank"
            # test
            preds_t, golds_t = [], []
            for g in gold_test:
                segs = by[g["video_id"]]
                q = rw.rewrite(g["query"])
                cand = [i for i, _ in BM25Retriever([s.text for s in segs]).search(q, top_k=20)]
                if not cand:
                    preds_t.append([])
                else:
                    mat = dense.encode([segs[i].text for i in cand])
                    order = [cand[j] for j, _ in cosine_search(dense.encode([q])[0], mat, top_k=5)]
                    preds_t.append([(segs[i].start_sec, segs[i].end_sec) for i in order])
                golds_t.append((g["gold_start"], g["gold_end"]))
            test = {"R@1": recall_at_k(preds_t, golds_t, 1), "R@3": recall_at_k(preds_t, golds_t, 3), "R@5": recall_at_k(preds_t, golds_t, 5)}

    open("data/reports/speech_boost3.md", "w", encoding="utf-8").write(
        f"# speech boost3\n\nbest={best_label}\n"
        f"dev_R@1={best['R@1']:.4f}\ntest_R@1={test['R@1']:.4f}\n"
        f"target={target:.4f} {'PASS' if best['R@1']>=target-1e-9 else 'FAIL'}\n"
    )
    if best["R@1"] < target - 1e-9:
        sys.exit(2)


if __name__ == "__main__":
    main()
