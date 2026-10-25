"""Every figure an example writes carries its seed (DESIGN.md section 10).

Section 10 says the seed is written into every artifact -- JSON report, plot metadata and the
console output. The figures once carried none. The check is static because the
examples are scripts, run end to end by ``make readme-check`` rather than imported here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).resolve().parent.parent / "examples").glob("*.py"))


def _savefig_calls(tree: ast.AST) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "savefig"
    ]


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.name)
def test_every_savefig_writes_the_seed_into_the_png_metadata(script: Path) -> None:
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for call in _savefig_calls(tree):
        keywords = {k.arg: k.value for k in call.keywords}
        assert "metadata" in keywords, f"{script.name}:{call.lineno} savefig without metadata"
        assert "SEED" in ast.unparse(keywords["metadata"]), f"{script.name}:{call.lineno}"


def test_the_check_sees_the_figures() -> None:
    total = sum(len(_savefig_calls(ast.parse(p.read_text(encoding="utf-8")))) for p in EXAMPLES)
    assert total >= 8
