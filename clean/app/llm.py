import hashlib
import json
import math
import re
from typing import List, Optional

import numpy as np

from app.config import (
    EMBEDDING_MODEL,
    LOCAL_EMBEDDING_DIM,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
)


def has_openai_key() -> bool:
    return bool(OPENAI_API_KEY)


def _get_client():
    """延迟导入，避免离线模式下没有配置 key 时过早初始化。"""
    from openai import OpenAI

    if OPENAI_BASE_URL:
        return OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    return OpenAI(api_key=OPENAI_API_KEY)


def call_llm(prompt: str, system: str = "你是一名严谨的中国法律AI助手。", temperature: float = 0.2) -> str:
    """
    调用 OpenAI Responses API 生成文本。
    如果没有 OPENAI_API_KEY，会抛出 RuntimeError，由上层 Agent 自动走离线规则。
    """
    if not has_openai_key():
        raise RuntimeError("未设置 OPENAI_API_KEY，当前为离线模拟模式。")

    client = _get_client()
    response = client.responses.create(
        model=OPENAI_MODEL,
        instructions=system,
        input=prompt,
        temperature=temperature,
    )
    return response.output_text.strip()


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    生成文本向量：
    - 有 OPENAI_API_KEY：调用 OpenAI embedding
    - 无 OPENAI_API_KEY：使用本地 hash embedding，便于 demo 跑通
    """
    if has_openai_key():
        client = _get_client()
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )
        vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
        return np.array(vectors, dtype="float32")

    return np.array([_local_hash_embedding(t) for t in texts], dtype="float32")


def _tokenize_for_hash(text: str) -> List[str]:
    """
    极简中文 token 化：
    - 提取连续英文/数字
    - 对中文做单字和二字片段
    这不是生产级分词，只是为了没有 API 时 demo 也能检索。
    """
    text = text.lower()
    words = re.findall(r"[a-z0-9_]+", text)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
    bigrams = ["".join(chinese_chars[i : i + 2]) for i in range(len(chinese_chars) - 1)]
    return words + chinese_chars + bigrams


def _local_hash_embedding(text: str, dim: Optional[int] = None) -> List[float]:
    dim = dim or LOCAL_EMBEDDING_DIM
    vec = np.zeros(dim, dtype="float32")
    tokens = _tokenize_for_hash(text)
    if not tokens:
        return vec.tolist()

    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % dim
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(float(np.dot(vec, vec)))
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def llm_json_or_none(prompt: str, system: str) -> Optional[dict]:
    try:
        text = call_llm(prompt=prompt, system=system, temperature=0.1)
        from app.utils import extract_json_object

        return extract_json_object(text)
    except Exception:
        return None


def dumps_for_prompt(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)
