# Legal Case Agent：法律案件智能处理系统 Demo

这是一个最小可运行的多 Agent 法律案件处理系统，适合先做原型验证。

## 功能链路

用户输入案件描述
→ 咨询分流 Agent
→ 案情结构化 Agent
→ FAISS 判例检索 Agent
→ 类案推理分析
→ 法律文书生成 Agent
→ 输出 Markdown 结果

## 技术栈

- Python
- OpenAI API / 兼容接口
- FAISS 本地向量检索
- JSON 模拟判例库
- CLI 命令行运行

## 安装

```bash
cd legal_case_agent
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## 配置 OpenAI API，可选

复制配置文件：

```bash
cp .env.example .env
```

在 `.env` 中填写：

```env
OPENAI_API_KEY=你的key
OPENAI_MODEL=gpt-5.5
EMBEDDING_MODEL=text-embedding-3-small
```

如果不填 `OPENAI_API_KEY`，系统会自动使用离线模拟模式，仍可跑通 demo。

## 运行

```bash
python -m app.main --case "我在一家公司工作8个月，公司一直没签劳动合同，现在突然辞退我，也没有支付补偿。我有工资流水、考勤记录和工作群聊天记录。"
```

首次运行会自动构建 FAISS 索引。修改 `data/cases.json` 后，可以强制重建索引：

```bash
python -m app.main --rebuild-index --case "房东提前收回房子，还不退押金，我有租赁合同和转账记录。"
```

## 输出

命令行会直接打印结果，并保存到：

```text
outputs/result.md
```

## 免责声明

本项目仅用于技术演示、学习和初步信息整理，不构成正式法律意见。生产环境应接入真实法律数据库、权限控制、日志审计、律师复核和合规安全机制。
