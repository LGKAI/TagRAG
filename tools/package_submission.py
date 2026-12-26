"""Create the private LM40 submission from project files and nine CV04 inputs."""
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "submission"
REPORT = "report/LM40_Report.pdf"
INPUTS = [
    f"data/CV04/CV04_VPO_{book}/04_dong_hang/VPO_{book}_{kind}.tsv"
    for book in ("01", "02", "03")
    for kind in ("parallel", "provenance")
] + [
    "data/CV04/CV04_VPO_01/02_ocr_tho/ocr_results.jsonl",
    "data/CV04/CV04_VPO_03/02_ocr_tho/ocr_results.jsonl",
    "data/CV04/CV04_VPO_03/01_nguon/bai_03_thien_tong_chi_nam_tu_dich_nghia.txt",
]


def project_files():
    """Use tracked paths, with explicit exceptions for the local Stage 0 inputs."""
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "README.md", "requirements*.txt", "config.json",
         "src", "tests", "notebooks", "tools/package_submission.py", "data/processed", "data/eval", "data/extra",
         "data/supplements", "docs/*.md", "outputs", "local", "report"],
        cwd=ROOT,
    ).decode("utf-8").split("\0")
    names = set(filter(None, tracked)) | set(INPUTS)
    required = {REPORT, "README.md", "config.json", "data/eval/eval_questions.jsonl",
                "outputs/stage5_evidence/summary.json", "src/stage0/preprocess_corpus.py"}
    if not required <= names or sum(n.endswith(".ipynb") for n in names) != 7:
        raise ValueError("Incomplete LM40 repository. Check tracked files and notebooks.")
    for name in sorted(names):
        path = ROOT / name
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise FileNotFoundError(name)
        if path.suffix.lower() in {".zip", ".log", ".pyc", ".env"} or path.name.startswith(".env"):
            raise ValueError(f"Unexpected submission file: {name}")
    return sorted(names)


def main():
    names = project_files()
    DEST.mkdir(exist_ok=True)
    target = DEST / "LM40_Source_Data.zip"
    temp = target.with_suffix(".tmp")
    try:
        with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=6) as archive:
            for name in names:
                archive.write(ROOT / name, f"LM40/{name}")
        with ZipFile(temp) as archive:
            if archive.testzip() or archive.namelist() != [f"LM40/{n}" for n in names]:
                raise ValueError("Archive verification failed")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    shutil.copyfile(ROOT / REPORT, DEST / Path(REPORT).name)
    print(f"{target} ({len(names)} files, {target.stat().st_size:,} bytes)")
    print(DEST / Path(REPORT).name)


if __name__ == "__main__":
    main()
