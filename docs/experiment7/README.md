# 实验 7 课程答疑原型

原型接入现有上传题目页面，也可用同一业务函数运行固定测试集。
模型参数和 Prompt 集中在 `app/prototype_config.py`，密钥由进程环境提供。
在项目根目录按 `.env.example` 设置本地环境变量。以下是 PowerShell 的运行方式。

```powershell
$env:DASHSCOPE_API_KEY = (Get-Content -Raw -LiteralPath .\APIkey.txt).Trim()
.\venv\Scripts\python.exe run.py
```

访问 http://127.0.0.1:5000/upload，选择课程答疑原型并提交文字题目。
初版以直接千问回答为基线，使用同一测试集和结构化结果校验。
固定输入及判定条件位于 `tests/fixtures/prototype_cases.json`。
评测文件会记录输入及原始模型输出。请使用自行编写的测试题，不要将真实学生的问答写入对外发布的评测文件。

```powershell
.\venv\Scripts\python.exe scripts/evaluate_prototype.py --profile direct-v1 --output logs/prototype-v1.jsonl
```
