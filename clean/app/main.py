import argparse
from pathlib import Path

from app.agents import run_pipeline
from app.config import RESULT_PATH
from app.llm import has_openai_key
from app.utils import pretty_json


def render_markdown(result: dict) -> str:
    similar = result["相似案例"]
    similar_text = []
    for i, c in enumerate(similar, 1):
        laws = "、".join(c.get("law_refs", []))
        similar_text.append(
            f"{i}. **{c.get('title')}**\n"
            f"   - 类型：{c.get('case_type')}\n"
            f"   - 相似度：{c.get('similarity_score')}\n"
            f"   - 摘要：{c.get('summary')}\n"
            f"   - 裁判观点：{c.get('judgment')}\n"
            f"   - 参考依据：{laws}\n"
        )

    return f"""# Legal Case Agent 运行结果

> {result['免责声明']}

## 1. 咨询分流 Agent 输出
```json
{pretty_json(result['咨询分流'])}
```

## 2. 案情结构化 Agent 输出
```json
{pretty_json(result['案情结构化'])}
```

## 3. 判例检索 Agent 输出：Top 3 相似案例
{chr(10).join(similar_text)}

## 4. 类案推理分析
{result['类案分析']}

## 5. 法律文书生成
{result['法律文书']}
"""


def main():
    parser = argparse.ArgumentParser(description="Legal Case Agent CLI Demo")
    parser.add_argument("--case", type=str, help="直接传入案件描述文本")
    parser.add_argument("--file", type=str, help="从 txt 文件读取案件描述")
    parser.add_argument("--rebuild-index", action="store_true", help="重新构建 FAISS 向量索引")
    args = parser.parse_args()

    if args.file:
        case_text = Path(args.file).read_text(encoding="utf-8")
    elif args.case:
        case_text = args.case
    else:
        print("请输入案件描述，输入完成后按 Enter：")
        case_text = input("> ").strip()

    if not case_text:
        raise SystemExit("案件描述不能为空。")

    mode = "OpenAI API 模式" if has_openai_key() else "离线模拟模式"
    print(f"\n当前运行模式：{mode}")
    print("开始处理案件...\n")

    result = run_pipeline(case_text, rebuild_index=args.rebuild_index)
    markdown = render_markdown(result)

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(markdown, encoding="utf-8")

    print(markdown)
    print(f"\n结果已保存到：{RESULT_PATH}")


if __name__ == "__main__":
    main()
