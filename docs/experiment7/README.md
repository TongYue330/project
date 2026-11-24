# 实验 7 课程答疑原型

原型接入现有上传题目页面，也可用同一业务函数运行固定测试集。
模型参数和 Prompt 集中在 `app/prototype_config.py`，密钥由进程环境提供。
在项目根目录按 `.env.example` 设置本地环境变量。以下是 PowerShell 的运行方式。

```powershell
$env:DASHSCOPE_API_KEY = (Get-Content -Raw -LiteralPath .\APIkey.txt).Trim()
.\venv\Scripts\python.exe run.py
```

访问 http://127.0.0.1:5000/upload，选择课程答疑原型并提交文字题目。
初版以直接千问回答为基线。修订版默认启用关键词 RAG，过滤纯标题和弱匹配片段，最多取三条。
两版使用相同测试集和结构化结果校验。修订版额外核对引用的来源 ID 与原文，回答写入历史前进行校验。
固定输入及判定条件位于 `tests/fixtures/prototype_cases.json`。
评测文件会记录输入及原始模型输出。请使用自行编写的测试题，不要将真实学生的问答写入对外发布的评测文件。

```powershell
.\venv\Scripts\python.exe scripts/evaluate_prototype.py --profile direct-v1 --output logs/prototype-v1.jsonl
.\venv\Scripts\python.exe scripts/evaluate_prototype.py --profile rag-v2 --output logs/prototype-v2.jsonl
.\venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

正常解答与引用随文字题目一起保存到 SQLite。资料不足、需补充题干或超出答疑范围时，
页面显示对应反馈并保留输入。超时、调用失败与引用错误同样给出提示。
运行日志在 `logs/app.log`，通过 run_id、阶段、候选资料、Token 与耗时定位问题。
自动检查验证引用确实是本轮所提供的原文，课程事实、要点完整性与证据是否支持答案需人工核对。
