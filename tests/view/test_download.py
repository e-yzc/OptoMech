"""The download page offers published files and independently buildable editions."""

import re
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / "docs/site/download.html"


def test_download_targets_and_links():
    html = PAGE.read_text(encoding="utf-8")
    targets = runpy.run_path(str(PAGE.parents[2] / "build_dist.py"))["TARGETS"]
    assert sorted(re.findall(r'<code>uv run build_dist.py ([a-z-]+)</code>', html)) == sorted([*targets, "all"])
    assert 'href="https://github.com/e-yzc/OptoMech/releases/download/v0.1.0/OptoMech.html"' in html
    assert "/releases/download/viewer/" not in html
    assert ".click()" not in html
    for name in ("optic.svg", "style.css", "beam_expander.svg"):
        assert f'"../{name}"' in html


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the browser platform selector")
def test_download_selector():
    html = PAGE.read_text(encoding="utf-8")
    selector = re.search(r"<script>(.*?)</script>", html, re.S)[1].split("const systems")[0]
    checks = """
import assert from 'node:assert/strict';
const select = (os, cpu, ua='', bits='64') => platform({
  userAgent: ua, platform: os, userAgentData: {
    getHighEntropyValues: async () => ({architecture:cpu,bitness:bits})
  }
});
assert.equal(await select('macOS','arm','Mac Intel'), 'macos-arm64');
assert.equal(await select('macOS','x86'), 'macos-amd64');
assert.equal(await select('Windows','x86'), 'windows-amd64');
assert.equal(await select('Win32','','Win64; x64'), 'windows-amd64');
assert.equal(await select('Linux','','Linux x86_64'), 'linux-amd64');
assert.equal(await select('Linux','x86','CrOS x86_64'), undefined);
assert.equal(await select('Windows','arm','Win64'), undefined);
assert.equal(await select('Windows','x86','','32'), undefined);
assert.equal(await select('Linux','','Android'), undefined);
assert.equal(await select('MacIntel','','Intel Mac OS X'), undefined);
assert.equal(await platform({platform:'MacIntel',userAgent:'Macintosh',maxTouchPoints:5}), undefined);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=selector + checks, text=True, check=True)
