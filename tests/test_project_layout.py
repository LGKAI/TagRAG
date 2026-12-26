"""Check offline entry points, local documentation links and notebook source cells."""
import ast
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


class TestLayout(unittest.TestCase):
    def test_notebook_entry_points(self):
        notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 7)
        for path in notebooks:
            with self.subTest(notebook=path.name):
                nb = json.loads(path.read_text(encoding="utf-8"))
                modules = set()
                for cell in nb["cells"]:
                    if cell["cell_type"] != "code":
                        continue
                    source = "".join(cell["source"])
                    compile(source, str(path), "exec")
                    for node in ast.walk(ast.parse(source)):
                        if isinstance(node, ast.Constant) and isinstance(node.value, str):
                            if re.fullmatch(r"src\.stage[0-5]\.\w+", node.value):
                                modules.add(node.value)
                self.assertTrue(modules)
                for module in modules:
                    self.assertTrue(ROOT.joinpath(*module.split(".")).with_suffix(".py").is_file(), module)

    def test_local_documentation_links(self):
        files = [ROOT / "README.md", *(ROOT / "docs").glob("*.md"),
                 *(ROOT / "outputs").rglob("README.md"), *(ROOT / "data").glob("*/*.md")]
        for path in files:
            for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if target.startswith(("#", "https://", "http://")):
                    continue
                local = path.parent / unquote(target.split("#")[0])
                self.assertTrue(local.exists(), f"{path.name} links to {target}")
