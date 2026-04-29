import json
import re
from pathlib import Path
from typing import Any, Dict, List


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def extract_json_object(text: str) -> Dict[str, Any]:
    """
    从大模型输出中尽量提取第一个 JSON 对象。
    大模型有时会在 JSON 前后加解释文字，所以这里做容错。
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("未找到 JSON 对象")
    return json.loads(match.group(0))


def pretty_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"[。！？；;\n]+", text)
    return [p.strip() for p in parts if p.strip()]


def extract_dates(text: str) -> List[str]:
    patterns = [
        r"\d{4}年\d{1,2}月\d{1,2}日",
        r"\d{4}年\d{1,2}月",
        r"\d{1,2}月\d{1,2}日",
        r"\d{4}[-/]\d{1,2}[-/]\d{1,2}",
    ]
    dates: List[str] = []
    for pattern in patterns:
        dates.extend(re.findall(pattern, text))
    return list(dict.fromkeys(dates))
