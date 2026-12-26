#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Render or verify both README performance images from the shared template."""

import argparse
import re
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

SKILL = Path(__file__).resolve().parents[1]
ROOT = SKILL.parents[2]
TEMPLATE = SKILL / "assets" / "performance.html"


def check_font(page: Page, expected: str) -> None:
    """Check the font Chromium actually used so missing CJK glyphs do not reach the README."""
    session = page.context.new_cdp_session(page)
    session.send("DOM.enable")
    session.send("CSS.enable")
    root = session.send("DOM.getDocument")["root"]["nodeId"]
    title = session.send("DOM.querySelector", {"nodeId": root, "selector": "h1"})
    fonts = session.send("CSS.getPlatformFontsForNode", title)["fonts"]
    session.detach()
    if not any(font["familyName"].startswith(expected) for font in fonts):
        raise SystemExit(f"Chromium did not use {expected}. Check the installed fonts before exporting.")


def check_alt_text(page: Page, readme: Path, image: Path) -> None:
    """Match the bar values in the image description, independent of language and order."""
    path = re.escape(image.relative_to(ROOT).as_posix())
    match = re.search(rf"!\[([^\n]*)\]\({path}\)", readme.read_text(encoding="utf-8"))
    if not match:
        raise SystemExit(f"Missing performance image in {readme.name}")
    labels = page.locator(".bar.mega strong, .bar.all strong").all_inner_texts()
    values = sorted(label.lstrip("+") for label in labels)
    if sorted(re.findall(r"-?\d+(?:\.\d+)?[×%]", match[1])) != values:
        raise SystemExit(f"Update the performance image description in {readme.name} to match {values}")


def render(check: bool) -> None:
    """Render both languages before writing either file. Check mode is read-only."""
    images = {}
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1128, "height": 2100}, device_scale_factor=2, color_scheme="light")
        page.on("pageerror", lambda error: errors.append(str(error)))
        for suffix, fragment, font in (("", "", "DejaVu Sans"), (".zh", "#zh", "Noto Sans CJK SC")):
            page.goto(TEMPLATE.as_uri() + fragment)
            page.evaluate("document.fonts.ready")
            if errors:
                raise SystemExit(f"Template error: {errors[0]}")
            check_font(page, font)
            image = ROOT / "docs" / "images" / f"performance{suffix}.png"
            if check:
                check_alt_text(page, ROOT / f"README{suffix}.md", image)
            images[image] = page.locator("figure").screenshot()
        browser.close()

    for image, data in images.items():
        if check:
            if not image.is_file() or image.read_bytes() != data:
                raise SystemExit(f"{image.name} differs from the rendered template. Check the fonts and re-export.")
        else:
            image.write_bytes(data)
        print("Verified" if check else "Wrote", image.relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify both PNGs and README bar values without writing.")
    render(parser.parse_args().check)
