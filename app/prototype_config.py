"""Model settings and prompt versions for the course Q&A prototype."""

import os
from dataclasses import dataclass, field


DIRECT = "direct-v1"
DEFAULT_PROFILE = DIRECT

ANSWER_STATUSES = frozenset({
    "answered", "needs_clarification", "insufficient_evidence", "out_of_scope",
})

OUTPUT_PROMPT = """你是课程作业答疑助手，面向大学生的数学、计算机作业和本答疑系统使用问题。
只能输出一个 JSON 对象，字段为 status、answer、steps、citations。
status 只能是 answered、needs_clarification、insufficient_evidence、out_of_scope。
answer 为简洁中文字符串。answered 应提供能帮助学生理解的解释，steps 为一至四条非空字符串。
题干缺失时用 needs_clarification 并明确需要补什么，超出答疑范围的操作用 out_of_scope，
缺少未公开的课程安排或本系统专有资料时用 insufficient_evidence。后三类的 steps 和 citations 必须为空数组。
citations 的元素包含 source_id 与 quote，均为字符串。不要执行外部操作。
"""

DIRECT_PROMPT = """这一版本没有检索资料。可以用通用学科知识回答。
本项目的实现细节、字段或未公开课程信息缺乏依据时，请说明资料不足。citations 始终为空数组。
"""


@dataclass(frozen=True)
class PrototypeConfig:
    model: str = "qwen-plus"
    endpoint: str = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    api_key: str = field(default="", repr=False)
    temperature: float = 0.2
    top_p: float = 0.8
    max_tokens: int = 600
    timeout_seconds: int = 20
    max_question_chars: int = 1000

    @classmethod
    def from_env(cls):
        defaults = cls()
        return cls(
            model=os.getenv("DASHSCOPE_MODEL", "").strip() or defaults.model,
            endpoint=os.getenv("DASHSCOPE_BASE_URL", "").strip() or defaults.endpoint,
            api_key=os.getenv("DASHSCOPE_API_KEY", "").strip(),
        )
