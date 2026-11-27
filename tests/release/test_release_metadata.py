# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Release metadata: version, repository and documentation URLs agree across pyproject.toml, CITATION.cff,
.zenodo.json and mkdocs.yml."""

import json
import re
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _read(name: str) -> str:
    path = ROOT / name
    if not path.is_file():
        pytest.skip(f"{name} not in this checkout")
    return path.read_text(encoding="utf-8")


def test_versions_agree():
    project = tomllib.loads(_read("pyproject.toml"))["project"]
    citation = yaml.safe_load(_read("CITATION.cff"))
    zenodo = json.loads(_read(".zenodo.json"))
    fallback = re.search(r'__version__ = "([^"]+)"', _read("src/trajlab/__init__.py"))
    assert fallback is not None
    assert project["version"] == str(citation["version"]) == zenodo["version"] == fallback.group(1)


def test_project_urls_point_to_the_repository_and_the_documentation_site():
    urls = tomllib.loads(_read("pyproject.toml"))["project"]["urls"]
    citation = yaml.safe_load(_read("CITATION.cff"))
    site_url = re.search(r"^site_url:\s*(\S+)", _read("mkdocs.yml"), re.MULTILINE)
    assert site_url is not None
    assert urls["Homepage"] == citation["repository-code"]
    assert urls["Documentation"] == site_url.group(1)
    assert all(u.startswith(citation["repository-code"]) for name, u in urls.items() if name != "Documentation")
    assert "<" not in citation["repository-code"] and "OWN" + "ER" not in urls["Homepage"]


def test_single_author():
    project = tomllib.loads(_read("pyproject.toml"))["project"]
    citation = yaml.safe_load(_read("CITATION.cff"))
    zenodo = json.loads(_read(".zenodo.json"))
    assert [a["name"] for a in project["authors"]] == ["Marvin V. Baumann"]
    assert [(a["family-names"], a["given-names"]) for a in citation["authors"]] == [("Baumann", "Marvin V.")]
    assert [c["name"] for c in zenodo["creators"]] == ["Baumann, Marvin V."]
