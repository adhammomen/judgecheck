"""Guards on what the published tree says about itself.

1. **No shipped file names unpublished working files or build-process terms.** Every public
   file -- source, tests, the design document, the README -- explains what a statistic is, why
   a rule holds, and what an earlier version got wrong and how a test now pins it, in the
   sentence itself. The terms are held as sha256 digests of their lowercased token runs, so
   this file is scanned like every other and carries none of them itself.
2. **The README's stated test count is the collected suite.** The count is prose, and the
   output checker only sees fenced blocks.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"

# Working files tracked beside the source that the published tree does not contain: digests
# of a lowercased file name, or of the prefix (up to and including a hyphen) that names a
# family of them.
NOT_SHIPPED = frozenset(
    {
        "12680dc716b00eb0b8bfebcc6c0395eb6b06194c1566489d626dcd0b9a229a0c",
        "22c2a3755137d3855db905740872b5b57673166f657825f7b3b97046867d51e0",
        "e4d81af1562da8291024daaa8c42f1772c16763fbc576d22cf952b82bfa46033",
        "f9664557a618902f59150b565e5129d4230629232066e7bb8fc8ad8b2255df60",
    }
)

# Digests of banned token runs. A line (and each file's path) is lowercased and cut at every
# punctuation mark other than a hyphen or a full stop; each piece is tokenised into words,
# numbers (any token that starts with a digit is written `#`), hyphens and full stops; every
# run of one to four consecutive tokens within a piece, joined by single spaces, is hashed
# and looked up here. A word with digits inside it (`run1`, `x7`) stays one token.
BANNED = frozenset(
    {
        "013d426819a5cd93d518009f3053258614768e890d62662beab80f5602879d38",
        "09cf980b5ff304ac11b7f6d2c5c263da2a867425798ef5cc5d2ebcf55c4fcd23",
        "13ee63c4d9e27f83d68f4741bc0895897e3d5736a78c96a531cbad603cf2831c",
        "14f442095e3ffa3605fdc37b51487c99193417d4b7aeac2f662f6697085abcee",
        "1888e00a941accb0d56e368e430eb48a289d7b1d5ed8b61438a0573b39c57449",
        "1dc455eb39e2845d0bc839accc5a45b9a9e02bb9ac99c6b9a4a068977489880e",
        "30f70ea187c4d53001caf1fd2431b9cbf6852daf454b46c89eee9884569afe7c",
        "375d8f3d46fc5ba67d5228a619dcbb46ee23cb1dd0723cb7d4e6f84f0fa64387",
        "59458508a0827cff5f80ed091ebd8808fbe67c97357b58ca00a278e7359dec20",
        "6a83f9222c780a1d2078c3827941447c6e31cf12d68dfdb62c1b847d496d885a",
        "6caf478de5dc7edd3f52963a47802c95a71fa387bab113d517b7f6c42ce9937d",
        "8f383ccddc6f17eb57a96c711523e4a8072d8e791b4a773ea0153e0d993d03e1",
        "ab573e8139691e9cd11b24bc78f1d689c3d703129d0f21f278291dfae3b00f22",
        "dbc6458ead8457d66eab5ac6c3eaab3166e277f3716bc46b4c39902348d6d789",
        "f3c0bfb9c2c8ee1156b86774d244893368ce97638d19374eee22487f37825cc4",
        "fc4c93522e3e4c5a69e93fdba15872aa81cdfd7519b4704ff489fd6b15724175",
    }
)
TOKEN = re.compile(r"[a-z0-9]+|[-.]")
BREAK = re.compile(r"[^\w\s.-]")
LONGEST = 4


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_shipped(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1].lower()
    if digest(name) in NOT_SHIPPED:
        return False
    prefixes = (name[: i + 1] for i, char in enumerate(name) if char == "-")
    return not (name.endswith(".md") and any(digest(p) in NOT_SHIPPED for p in prefixes))


def shipped_files() -> list[Path]:
    """Every tracked file the publish export keeps."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
        rel = [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - no git, no index
        rel = [
            p.relative_to(ROOT).as_posix()
            for p in ROOT.rglob("*")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(ROOT).parts)
        ]
    files = [ROOT / p for p in rel if is_shipped(p)]
    return sorted(f for f in files if f.is_file())


def banned_in(line: str, banned: frozenset[str] = BANNED) -> bool:
    for piece in BREAK.split(line.lower()):
        tokens = ["#" if t[0].isdigit() else t for t in TOKEN.findall(piece)]
        for n in range(1, LONGEST + 1):
            for i in range(len(tokens) - n + 1):
                if digest(" ".join(tokens[i : i + n])) in banned:
                    return True
    return False


def vocabulary_hits(path: Path) -> list[str]:
    rel = path.relative_to(ROOT).as_posix()
    hits = [f"{rel} (the path)"] if banned_in(rel) else []
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:  # a binary asset, nothing to read
        return hits
    for number, line in enumerate(text.splitlines(), start=1):
        if banned_in(line):
            # The line number only: echoing the line would print the term being guarded.
            hits.append(f"{rel}:{number}")
    return hits


def test_the_scan_covers_the_tree() -> None:
    names = {p.relative_to(ROOT).as_posix() for p in shipped_files()}
    assert "README.md" in names
    assert "DESIGN.md" in names
    assert "pyproject.toml" in names
    assert "src/judgecheck/report.py" in names
    assert "tests/test_alpha.py" in names
    assert ".github/workflows/ci.yml" in names
    assert Path(__file__).resolve() in shipped_files(), "this guard must scan itself"


def test_the_tokeniser_sees_terms_across_case_hyphens_and_numbers() -> None:
    # Built from neutral words, so the check of the mechanism names nothing it guards.
    banned = frozenset({digest("alpha #"), digest("alpha - #"), digest("beta . md")})
    for sample in [
        "Alpha 3 found the report printing the ceiling",
        "an alpha-7 correction",
        "(ALPHA 12: this sentence promised CSV)",
        "Alpha 15's pair view kept every unit",
        "alpha 6b",
        "recorded in Beta.md",
    ]:
        assert banned_in(sample, banned), sample
    for sample in [
        "judge:x#alpha1",
        "alpha-to-alpha stability",
        "alphas feed stability",
        "named alpha00 to alpha10",
        "alphabet 3",
        "beta.mdx",
    ]:
        assert not banned_in(sample, banned), sample
    # The real set stays silent on the statistics vocabulary it sits beside.
    for sample in [
        "judge:x#run1",
        "run-to-run stability",
        "runs feed stability",
        "the runs are named run00 to run10",
        "phased out",
    ]:
        assert not banned_in(sample), sample


def test_no_shipped_file_names_unpublished_working_files_or_build_process_terms() -> None:
    hits: list[str] = []
    for path in shipped_files():
        hits.extend(vocabulary_hits(path))
    assert not hits, "a banned term in a shipped file, at:\n" + "\n".join(hits)


def test_readme_test_count_matches_the_collected_suite(request: pytest.FixtureRequest) -> None:
    config = request.config
    filtered = (
        config.getoption("file_or_dir")  # a path or node id narrows the collection
        or config.getoption("keyword")
        or config.getoption("markexpr")
        or config.getoption("lf", default=False)
        or config.getoption("failedfirst", default=False)
    )
    if filtered:
        pytest.skip("the README count is checked only on an unfiltered full collection")
    head = "\n".join(README.read_text(encoding="utf-8").splitlines()[:40])
    found = re.findall(r"\b(\d{3,5}) tests\b", head)
    assert len(found) == 1, f"expected one '<n> tests' claim on the README's first screen: {found}"
    assert int(found[0]) == request.session.testscollected
