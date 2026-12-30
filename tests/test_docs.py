"""What the documents promise: the example runs, every link and picture is there, and the calls and defaults they name exist."""
import re
import sys
from pathlib import Path

import mistabra.ontology as ontology
from mistabra.core import Settings

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def test_the_example_of_the_new_engine_runs(tmp_path, capsys):
    sys.path.insert(0, str(ROOT / "examples"))
    import ontology_cold_store
    j = ontology_cold_store.main(offline=True, path=str(tmp_path / "case.sqlite"))
    assert j.state.hypotheses["H1"].is_lambda and j.state.strength("H1") > 0 and len(j.state.hypotheses) > 1
    assert "o1" in capsys.readouterr().out


def test_links_and_pictures_exist():
    slug = lambda h: re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-")
    for d in DOCS:
        for to in re.findall(r"\]\(([^)\s]+)\)", d.read_text(encoding="utf-8")):
            if to.startswith("http"):
                continue
            name, _, part = to.partition("#")
            f = (d.parent / name) if name else d
            assert f.exists(), f"{d.name}: {to}"
            if part and f.suffix == ".md":
                assert part in {slug(h) for h in re.findall(r"^#+ (.+)$", f.read_text(encoding="utf-8"), re.M)}, f"{d.name}: {to}"


def test_the_spec_names_what_there_is():
    text = (ROOT / "docs" / "mistabra_ontology_spec_v4.md").read_text(encoding="utf-8")
    s, code = Settings(), (ROOT / "mistabra" / "ontology" / "journal.py").read_text(encoding="utf-8")
    for name, default in re.findall(r"^\| `(\w+)` \| (?:`\w+`|–) \| ([\d.]+) \|", text, re.M):
        assert getattr(s, name) == float(default), name
    kinds = re.findall(r"`((?:hypothesis|support|relevance|replacement|risk|context|thresholds)_\w+|reviewed)`", text)
    assert len(set(kinds)) >= 8 and all(f'"{k}"' in code for k in kinds)
    assert all(hasattr(ontology, n) for n in ("Journal", "Observation", "observe", "study", "Support", "LeadsTo", "Conflict", "NotAllowed"))
    assert "joint signal" not in " ".join(d.read_text(encoding="utf-8").lower() for d in DOCS)


def test_the_code_in_the_readme_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MISTABRA_FORCE_FAKE", "1")
    scope: dict = {}
    exec(re.search(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S)[1], scope)
    st = scope["case"].state
    assert st.hypotheses["H1"].is_lambda and st.supports["H1", ("o2",)].is_lambda and st.supports["H1", ("o2",)].status == "confirmed"
