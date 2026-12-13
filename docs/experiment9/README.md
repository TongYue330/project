# 实验9 Harness 可靠性与迭代优化

## 版本和数据

| 阶段 | Commit | 模型 | 输出上限 | 格式异常补发 |
| --- | --- | --- | --- | --- |
| 实验8基线 | 0cd0cdb | qwen4-max | 600 Token | 0 |
| 第一轮 | b091d0b | qwen4-max | 600 Token | 最多 1 次 |
| 第二轮 | 49eebc1 | qwen4-max | 1200 Token | 最多 1 次 |

三个版本使用同一个实验七 RAG Prompt、temperature 0.2、top_p 0.8、单次网络请求超时 20 秒、top_k 3 和最低关键词分数 0.08。测试集在 tests/fixtures/harness_cases.json，含 13 个真实模型用例、2 个输入校验用例和 4 个受控模型边界用例。运行记录包含测试集、知识文件与配置文件的 SHA-256，可以检查比较条件。两轮依实际执行先后记录，未将同日的运行标成间隔一周的实测。

## 复现

安装 requirements.txt，进入项目根目录，在 PowerShell 设置实验模型和本机密钥。config.env.example 为配置样例，未填写任何秘密。下列命令在当前版本或实验九记录分支执行。

~~~powershell
$env:DASHSCOPE_API_KEY = (Get-Content -Raw -LiteralPath .\APIkey.txt).Trim()
$env:DASHSCOPE_MODEL = 'qwen4-max'
$evalRoot = Join-Path $env:TEMP ('course-qa-exp9-' + [guid]::NewGuid().ToString('N'))
New-Item -Force -ItemType Directory -Path $evalRoot | Out-Null
foreach ($rev in @('0cd0cdb','b091d0b','49eebc1')) {
    $snapshot = Join-Path $evalRoot $rev
    $zip = Join-Path $evalRoot ($rev + '.zip')
    git archive -o $zip $rev
    Expand-Archive -LiteralPath $zip -DestinationPath $snapshot
    .\venv\Scripts\python.exe -B scripts/evaluate_harness.py --source $snapshot --commit (git rev-parse $rev) --output (Join-Path $evalRoot ($rev + '.json'))
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $rev" }
}
~~~

重复检查时在命令末尾附加 --repeat 3 --only Q07 Q09 H18，并另取输出文件名。评测入口通过 Flask test_client 调用真实任务路由，依次读取状态。每例新建 SQLite、浏览器 Cookie 和提交编号，运行后关闭工作线程。读取固定本地资料，不附带历史消息，应用不复用结果缓存。H15 仅在同一用例中复用提交编号以验证幂等。H16 至 H19 只替换外部模型请求边界，应用仍执行检索、结构检查、引用校验和业务处理。

结果文件每完成一例就保存，未启动的行保留 not_run。pending 须按测试集 criteria 人工阅读 answer、steps 和 evidence，在 human_review 写明 decision 与 reason，再将 decision 更新为 pass 或 fail。可运行 scripts/summarize_harness.py 输出复核后的通过率、耗时及用量。程序证据对应 checks、trace、http_trace、task_log 和 db_counts。网页端使用同一组环境变量运行 run.py。运行回归时使用 .\venv\Scripts\python.exe -B -m unittest discover -s tests -v。

## 已完成的评测

| 记录 | 通过 / 总数 | 失败 | 未执行 | 平均毫秒 | 真实调用次数 | Token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline.json | 18/19 | 1 | 0 | 3683 | 13 | 11362 |
| round1.json | 16/19 | 3 | 0 | 4848 | 16 | 14600 |
| round2.json | 19/19 | 0 | 0 | 3953 | 13 | 11835 |
| baseline-repeat.json | 4/9 | 5 | 0 | 4015 | 6 | 4945 |
| round2-repeat.json | 9/9 | 0 | 0 | 3727 | 6 | 4966 |

总用时包含完成的失败和受控超时用例。真实模型子集平均时间另见 JSON 的 mean_live_elapsed_ms。受控请求不计云端调用或 Token。以上评测合计 54 次云端请求、47708 Token。依据本次使用 qwen4-max 的可用免费额度，预计额外接口费为 0 元，实际账单以控制台为准。早期 qwen-plus 的 403 试探未进入正式比较。

H18 在第一轮通过，一次格式异常修复后仅生成待核阅草稿。Q02、Q03、Q07 在第一轮两次请求都触及 600 Token，JSON 截断，第二轮均恢复。H19 在两轮修改版每次最多发出两次受控请求，保留明确失败和空历史。Q07 在基线重复运行通过 1/3，最终版通过 3/3。样本量有限，保留人工核阅，继续关注长回答和远程时延。
