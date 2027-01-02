"""Shared Node.js runners for viewer controls and display tests."""

import shutil
import subprocess

import pytest

from optomech.view import server as viewer
from optomech.view.assets import interface_files, page_source


def run_js(modules, check):
    directory = viewer._PAGE.parent
    script = """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const THREE = await import('data:text/javascript;base64,'+readFileSync('three/three.module.min.js','base64'));
const handlers = {};
const window = {addEventListener(type,fn) { handlers[type] = fn; }};
"""
    for name in modules:
        script += interface_files()["/" + name].read_text().replace("import * as THREE from 'three';", "")
    subprocess.run(["node", "--input-type=module", "-"], input=script + check, text=True, cwd=directory, check=True)


HTML = page_source("index.html")


def _run(js):
    if not shutil.which("node"):
        pytest.skip("Node.js needed for the viewer client")
    subprocess.run(["node", "-"], input="const assert = require('assert').strict;\n" + js, text=True, check=True)


def _function(name):
    source = (viewer._PAGE.parent / "shared/lighting.js").read_text(encoding="utf-8") if name == "wavelengthRGB" else HTML
    start = source.index(f"function {name}(")
    return source[start:source.index("\n}", start) + 2]
