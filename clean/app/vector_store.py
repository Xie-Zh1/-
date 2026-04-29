from typing import Dict, List

import faiss
import numpy as np

from app.config import CASES_PATH, INDEX_PATH, META_PATH
from app.llm import embed_texts
from app.utils import read_json, write_json


def case_to_text(case: Dict) -> str:
    """把判例字段拼成适合做 embedding 的检索文本。"""
    return "\n".join(
        [
            f"标题：{case.get('title', '')}",
            f"案件类型：{case.get('case_type', '')}",
            f"基本事实：{case.get('facts', '')}",
            f"争议焦点：{case.get('focus', '')}",
            f"裁判观点：{case.get('judgment', '')}",
            f"摘要：{case.get('summary', '')}",
            f"法律依据：{'、'.join(case.get('law_refs', []))}",
        ]
    )


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = vectors.astype("float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


class CaseVectorStore:
    """
    使用 FAISS 做本地向量检索。
    这里用 IndexFlatIP + 向量归一化，实现余弦相似度检索。
    """

    def __init__(self):
        self.index = None
        self.cases: List[Dict] = []

    def build(self) -> None:
        self.cases = read_json(CASES_PATH)
        texts = [case_to_text(c) for c in self.cases]
        vectors = normalize(embed_texts(texts))

        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)

        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(INDEX_PATH))
        write_json(META_PATH, self.cases)

    def load_or_build(self) -> None:
        if INDEX_PATH.exists() and META_PATH.exists():
            self.index = faiss.read_index(str(INDEX_PATH))
            self.cases = read_json(META_PATH)
        else:
            self.build()

    def rebuild(self) -> None:
        self.build()

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        if self.index is None:
            self.load_or_build()

        query_vector = normalize(embed_texts([query]))

        # 如果之前用离线 embedding 建过索引，后来切换到 OpenAI embedding，
        # 向量维度可能不同；这里自动重建一次，避免 FAISS 维度报错。
        if self.index.d != query_vector.shape[1]:
            self.rebuild()
            query_vector = normalize(embed_texts([query]))

        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            case = dict(self.cases[int(idx)])
            case["similarity_score"] = round(float(score), 4)
            results.append(case)
        return results
