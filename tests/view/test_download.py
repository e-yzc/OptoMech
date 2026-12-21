"""Select a native launcher without navigating to a real release."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / "docs/site/download.html"


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the browser platform selector")
def test_download_selector():
    html = PAGE.read_text(encoding="utf-8")
    for system, extension in [("macos-arm64", "zip"), ("macos-amd64", "zip"),
                              ("windows-amd64", "exe"), ("linux-amd64", "tar.gz")]:
        url = f"https://github.com/e-yzc/OptoMech/releases/download/viewer/OptoMech-{system}.{extension}"
        assert f'id="{system}" href="{url}"' in html
    selector = re.search(r"<script>(.*?)</script>", html, re.S)[1].split("let chosen")[0]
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
