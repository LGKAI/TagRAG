"""Synchronize the offline data and Python sources in the Kaggle 5.9 notebook."""
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/stage5_kaggle_evidence_guided.ipynb"
PROGRAM = ROOT / "src/stage5/evidence_guided.py"
MODULES = (
    "stage4/evaluate",
    "common/llm_client",
    "stage5/kfr_strict",
    "stage5/evidence_retention",
    "stage4/human_eval",
    "stage5/error_analysis",
    "stage5/significance",
)


def snapshot():
    # Only text files. No local ballots, credentials, model weights or graph artifacts.
    paths = [f"src/{name}.py" for name in MODULES]
    paths.extend(["src/__init__.py", "src/common/__init__.py", "src/stage4/__init__.py", "src/stage5/__init__.py"])
    paths += ["data/eval/kfr_requirements.json", "data/extra/extra_questions.jsonl"]
    files = {name: (ROOT / name).read_text(encoding="utf-8") for name in paths}
    questions = "data/eval/eval_questions.jsonl"
    baseline = "outputs/inference/tagrag_hybrid.jsonl"
    group_b = [line for line in (ROOT / questions).read_text(encoding="utf-8").splitlines()
               if json.loads(line)["group"] == "B"]
    ids = {json.loads(line)["qid"] for line in group_b}
    files[questions] = "\n".join(group_b) + "\n"
    files[baseline] = "".join(line + "\n" for line in
                              (ROOT / baseline).read_text(encoding="utf-8").splitlines()
                              if json.loads(line)["qid"] in ids)
    if len(ids) != 24 or len(files[baseline].splitlines()) != 24:
        raise ValueError("Expected 24 paired CV04 questions")
    return json.dumps(files, sort_keys=True, ensure_ascii=False).encode("utf-8")


def sync(nb):
    raw = snapshot()
    archive = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    code = PROGRAM.read_text(encoding="utf-8")
    bundle = next(c for c in nb["cells"] if c["id"] == "lm40-evidence-3")
    runner = next(c for c in nb["cells"] if c["id"] == "lm40-evidence-4")
    before, after = "".join(bundle["source"]).split("ARCHIVE_SHA =", 1)
    after = after.split("payload = zlib.decompress", 1)[1]
    body = (before + 'ARCHIVE_SHA = "' + hashlib.sha256(raw).hexdigest() + '"\n'
            + 'ARCHIVE = """' + "\n".join(textwrap.wrap(archive, 2000))
            + '"""\npayload = zlib.decompress' + after)
    bundle["source"] = body.splitlines(keepends=True)
    head, tail = "".join(runner["source"]).split("SOURCE = r'''", 1)
    tail = tail.split("'''\nPROGRAM.write_text", 1)[1]
    if "'''" in code:
        raise ValueError("Runner must not contain a triple single-quote")
    runner["source"] = (head + "SOURCE = r'''" + code + "'''\nPROGRAM.write_text" + tail
                        ).splitlines(keepends=True)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    return nb


if __name__ == "__main__":
    notebook = sync(json.loads(NOTEBOOK.read_text(encoding="utf-8")))
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Updated", NOTEBOOK)
