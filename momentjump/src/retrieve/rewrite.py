"""Query 改写：口语问句 → 检索友好表述 + 别名/同义扩展。

讲解型的关键语义难点是「别名/同义」：讲解者一贯称某概念为 a，用户用别名 b
查询（如「多头注意力」 vs 「multi-head attention」）。本模块用规则 + 别名表桥接。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

# 口语疑问词 / 冗余填充词（会被剔除）
_STOP_PATTERNS = [
    "请问", "我想知道", "我想问", "有没有讲过", "有没有", "帮我找",
    "哪里讲了", "哪里讲到", "讲到", "讲一下", "说说", "解释一下",
    "是什么", "怎么", "如何", "能不能", "可不可以",
    "的地方", "的部分", "那一秒", "那一段", "的时刻",
]

# 默认别名表（可外部覆盖/扩充；讲解型术语别名）
DEFAULT_ALIASES: Dict[str, List[str]] = {
    "多头注意力": ["multi-head attention", "multihead attention", "多头自注意力"],
    "自注意力": ["self-attention", "self attention"],
    "交叉熵": ["cross-entropy", "cross entropy", "交叉熵损失"],
    "梯度消失": ["vanishing gradient", "梯度弥散"],
    "梯度爆炸": ["exploding gradient"],
    "词向量": ["word embedding", "词嵌入"],
    "transformer": ["Transformer", "transformers"],
    # 数据结构课（讲解型 seed）中英别名
    "线性表": ["linear list", "限性表"],
    "顺序表": ["sequential list", "顺序存储"],
    # 顺序表：对齐「逻辑上相邻/物理上也相邻」口述，避免漂到「存储密度」段
    "sequential list": ["顺序表", "逻辑上相邻", "物理上也相邻", "顺序存储", "逻辑相邻"],
    "单链表": ["singly linked list", "单链"],
    "singly linked list": ["单链表", "单链"],
    # EN 查询走映射/循环往复；中文「循环队列」仍保留取余以兼容其它问法
    "circular queue": ["循环队列", "环状", "映射", "循环往复", "整数域"],
    "undirected graph": ["没有方向", "边"],
    "directed graph": ["有方向", "弧"],
    "尾插法": ["指向表尾", "后插操作", "最后一个数据节点"],
    "队满": ["对满", "size", "maxsize"],
    "计数变量": ["size", "tag", "牺牲了一片", "不能浪费"],
    "循环队列": ["circular queue", "环状队列", "环状", "取余"],
    # 双端：别名宜窄（多加 deque/双端 会漂到后文操作段）
    "双端队列": ["双端对列", "操作受限的线性表"],
    "先序遍历": ["先根便利", "先根遍历", "根左右", "先访问根结点"],
    "中序遍历": ["中序便利", "终序便利", "左根右"],
    "后序遍历": ["后序便利", "左右根"],
    "二叉树": ["二叉数", "二差数"],
    "引用参数": ["引用类型", "同一份", "带回来", "形参"],
    "malloc": ["maloc", "申请", "释放", "free"],
    "克努特": ["KMP", "next", "失配", "主串"],
    "莫里斯": ["KMP", "next", "失配"],
    "普拉特": ["KMP", "next"],
    "失配": ["不回溯", "不需要再修改主串", "只需要修改模式串"],
    "不回退": ["不回溯", "不需要再修改主串"],
    "尾指针": ["指向表尾", "后插", "R这个节点"],
    "平方级": ["O的N方", "N方", "从头开始往后"],
    "树的高度": ["深度", "左子数的高度", "右子数的高度", "后序"],
    "最后面添加": ["Lens", "表尾", "i等于"],
    "不用挪动": ["表尾", "Lens加1", "不需要移"],
    "申请更大": ["malloc", "拓展", "增加顺序表"],
    "搬走旧数据": ["malloc", "free", "指针p"],
    "第 i 个位置": ["第i-1个节点", "前驱", "插入"],
    "空位": ["牺牲", "不能浪费", "存储空间"],
    "取余": ["映射", "循环往复", "整数域", "对为指针"],
    "根结点": ["根节点", "根左右", "左子树", "右子树"],
    "左右子树": ["左子数", "右子数", "根左右"],
}


class QueryRewriter:
    """规则 + 别名表的口语 query 改写器。"""

    def __init__(self, aliases: Optional[Dict[str, List[str]]] = None) -> None:
        self.aliases = aliases if aliases is not None else DEFAULT_ALIASES

    def strip_filler(self, query: str) -> str:
        q = query.strip()
        for p in _STOP_PATTERNS:
            q = q.replace(p, " ")
        return re.sub(r"\s+", " ", q).strip()

    def expand_aliases(self, query: str) -> str:
        parts = [query]
        for key, variants in self.aliases.items():
            if key.lower() in query.lower():
                parts.extend(variants)
        return " ".join(parts)

    def rewrite(self, query: str, expand_aliases: bool = True) -> str:
        q = self.strip_filler(query)
        if expand_aliases:
            q = self.expand_aliases(q)
        return q
