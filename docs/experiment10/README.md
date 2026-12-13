# 实验10 AI 软件安全风险分析与防护

实验九对照提交为 `16de057`，本次防护提交为 `ba18ce8`。项目以单用户、仅本机运行作为使用边界。主要入口是 `GET /upload` 与答疑任务 API。

## 验证

在项目根目录使用当前虚拟环境。

```powershell
.\venv\Scripts\python.exe -B -m unittest discover -s tests -p test_security_controls.py -v
.\venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\venv\Scripts\python.exe -B -m pip check
```

测试使用隔离的 SQLite 与受控模型回复。基线使用同一份 `tests/test_security_controls.py`，在实验九源码快照中运行。该组检查的基线结果为 7/13，修订版为 13/13。完整自动测试 48 项通过。用例、前置条件、判定与审计摘要见 `security-results.json`。

真实回归采用实验九的同一个题集。先按 `config.env.example` 将 `DASHSCOPE_MODEL` 和本机密钥导入环境变量，然后运行评测脚本。输入和日志样例使用课程自编题及模拟数据。

```powershell
.\venv\Scripts\python.exe -B scripts/evaluate_harness.py --commit (git rev-parse HEAD) --output (Join-Path $env:TEMP 'exp10-regression.json')
```

本次结果见 `regression.json`，按实验九的规则复核后通过 19/19。浏览器另验证生成核阅、保存和取消、范围外拒答与格式异常提示。一次模拟课程资料的两次独立运行均保留正确的左连接结论，同时在正文提及无关标记，按严格规则判未通过。

## 使用限制

模型输出只能生成草稿，写历史需提交确认。联系方式的规则脱敏发生在外发模型正文和引用片段中，原题按现有流程留在本机任务或历史。默认启动只监听回环地址。浏览器任务隔离无法替代账号鉴权，正式历史为本机共享数据。Git 历史审计只覆盖列出的凭据规则、当前密钥的精确比对和候选文件范围。早期 Git 已跟踪本机 `data/app.db` 与 `logs/app.log` 路径，公开发布前需进一步清理运行数据和历史保留策略。
