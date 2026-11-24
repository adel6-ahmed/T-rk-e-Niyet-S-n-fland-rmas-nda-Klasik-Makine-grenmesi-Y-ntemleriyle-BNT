"""Static checks on paper/ (braces, environments, macros, citations, refs) and build overleaf_paper.zip.
No LaTeX installation needed. Run after scripts/make_paper_assets.py.
"""
import re
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
BS = "\\"


def main():
    src = (PAPER / "main.tex").read_text(encoding="utf-8")
    tables = {f"{t.parent.name}/{t.name}": t.read_text(encoding="utf-8")
              for d in ("tables", "figures") for t in (PAPER / d).glob("*.tex")}
    for name, s in [("main.tex", src), *tables.items()]:
        assert s.count("{") == s.count("}"), f"unbalanced braces in {name}"
        stack = []
        for kind, env in re.findall(re.escape(BS) + r"(begin|end)\{([^}]+)\}", s):
            if kind == "begin":
                stack.append(env)
            else:
                assert stack and stack.pop() == env, f"environment mismatch '{env}' in {name}"
        assert not stack, f"unclosed environments {stack} in {name}"
    numbers = (PAPER / "numbers.tex").read_text(encoding="utf-8")
    defined = set(re.findall(re.escape(BS) + r"newcommand\{" + re.escape(BS) + r"(\w+)\}", numbers))
    used = set(re.findall(re.escape(BS) + r"(KnownAcc\w+|CharLR\w+|WordLR\w+|LSA\w+|EFive\w+|NPipelines|NRuns)\b", src))
    assert used <= defined, f"undefined number macros: {used - defined}"
    cites = {k.strip() for c in re.findall(re.escape(BS) + r"cite\{([^}]+)\}", src) for k in c.split(",")}
    bib = set(re.findall(r"@\w+\{([^,]+),", (PAPER / "refs.bib").read_text(encoding="utf-8")))
    assert cites <= bib, f"missing bib keys: {cites - bib}"
    labels = set(re.findall(re.escape(BS) + r"label\{([^}]+)\}", src + "".join(tables.values())))
    refs = set(re.findall(re.escape(BS) + r"ref\{([^}]+)\}", src))
    assert refs <= labels, f"undefined refs: {refs - labels}"
    out = PAPER.parent / "overleaf_paper.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["main.tex", "refs.bib", "numbers.tex"]:
            z.write(PAPER / f, f)
        for name in tables:
            z.write(PAPER / name, name)
    print(f"checks OK: {len(cites)} citations, {len(refs)} refs, {len(used)} number macros, "
          f"{len(bib - cites)} unused bib entries -> {out}")


if __name__ == "__main__":
    main()
