"""Exact, bounded arithmetic for complete numeric questions. Never run user code."""

import ast
import operator
import re
from fractions import Fraction


QUESTION = re.compile(
    r"(?:请问|请帮我|帮我|请)?\s*(?:计算一下|计算|算一下|算算|求值)?\s*:?\s*"
    r"(?P<expression>[0-9.+*/()\-][0-9.+*/()\- \t]*[0-9.)])\s*"
    r"(?:的结果|的值|结果)?\s*(?:等于|是|=)?\s*(?:多少|几)?\s*[?。!]*"
)
OPERATORS = {
    ast.Add: ("+", operator.add), ast.Sub: ("−", operator.sub),
    ast.Mult: ("×", operator.mul), ast.Div: ("÷", operator.truediv),
}


def _format(value):
    """Render finite decimals exactly; leave repeating values as fractions."""
    for places in range(21):
        number, remainder = divmod(abs(value.numerator) * 10**places, value.denominator)
        if not remainder:
            digits = str(number).zfill(places + 1)
            sign = "-" if value < 0 else ""
            return sign + (digits[:-places] + "." + digits[-places:] if places else digits)
    return str(value)


def calculate(question):
    text = question.translate(str.maketrans(
        "×÷−＋－＊／（）．＝？：！０１２３４５６７８９", "*/-+-*/().=?:!0123456789"
    ))
    match = QUESTION.fullmatch(text)
    if not match:
        return None
    expr = match["expression"].strip()
    if (len(expr) > 200 or "**" in expr or "//" in expr
            or not 1 <= len(re.findall(r"[+\-*/]", expr)) <= 24):
        return None
    steps = []

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expr, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if not isinstance(node, ast.BinOp) or type(node.op) not in OPERATORS:
            raise ValueError("unsupported expression")
        left, right = visit(node.left), visit(node.right)
        symbol, operation = OPERATORS[type(node.op)]
        value = operation(left, right)
        a, b = _format(left), _format(right)
        if right < 0:
            b = f"({b})"
        steps.append(f"{a} {symbol} {b} = {_format(value)}")
        return value

    try:
        tree = ast.parse(expr, mode="eval").body
        result = visit(tree)
    except (ValueError, SyntaxError):
        return None
    except ZeroDivisionError:
        return "needs_clarification", "除数不能为 0，请检查算式后重新提交。", []
    if not steps:
        return None
    if len(steps) == 1 and isinstance(tree.op, ast.Add):
        left, right = visit(tree.left), visit(tree.right)
        if left >= 0 and right >= 0:
            steps.append(f"验算：{_format(result)} − {_format(right)} = {_format(left)}，得到原来的第一个加数。")
    if len(steps) > 8:
        steps = ["按括号优先、先乘除后加减的顺序计算。", steps[-1]]
    return "answered", f"{expr} = {_format(result)}", steps
