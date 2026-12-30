#!/usr/bin/env python3
"""Checks that the links of src/*.mli into docs.nvidia.com still land on their entries.

    python3 tools/check_doc_links.py [FILE...]

NVIDIA renames anchors, and a link to one that is gone opens at the top of a page of
hundreds of entries. odoc checks no external link, so nothing else notices.

What it reads: every mention of docs.nvidia.com in the files, by default src/*.mli.
Each must be the target of an odoc link, {{:URL} text} or {:URL}, and the URL must
start with https://docs.nvidia.com/. Any other form is an error, so that no link goes
unchecked. Links to other hosts, and mentions in other files, are not read. Nor is the
text of a link compared with the entry it lands on.

Errors (exit 1): an anchor that is the id of no element of its page, a page that is
gone (404 or 410), and a link to a driver API page without an anchor.
Warnings (exit 0): a page that could not be read, whatever the reason. That says
nothing about its links. A page is asked for once, however many links it has.
"""

import collections
import html.parser
import http.client
import os
import pathlib
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

MENTION = re.compile(r"(\{:)?((?:https?://)?docs\.nvidia\.com[^\s{}]*)(\})?")


class Ids(html.parser.HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.ids = set()
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        self.ids.update(value for name, value in attrs if name == "id")


def report(level, where, message):
    path, line = where
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::{level} file={path},line={line}::{message}")
    else:
        print(f"{path}:{line}: {level}: {message}")


def main(files):
    if not files:
        os.chdir(pathlib.Path(__file__).resolve().parent.parent)
        files = sorted(map(str, pathlib.Path("src").glob("*.mli")))
    errors = links = unread = 0
    pages = collections.defaultdict(list)
    for path in files:
        text = pathlib.Path(path).read_text(encoding="utf-8")
        for m in MENTION.finditer(text):
            links += 1
            where = path, text.count("\n", 0, m.start()) + 1
            page, anchor = urllib.parse.urldefrag(m[2])
            if not (m[1] and m[3] and page.startswith("https://docs.nvidia.com/")):
                errors += 1
                report("error", where, f"not an odoc link to the site: {m[2]}")
                continue
            if not anchor and "/cuda-driver-api/" in page:
                errors += 1
                report("error", where, f"no anchor, so it opens at the top: {page}")
            pages[page].append((where, urllib.parse.unquote(anchor)))
    if not links:
        sys.exit("error: no link to docs.nvidia.com found")

    for page, uses in pages.items():
        try:
            with urllib.request.urlopen(page, timeout=60) as answer:
                ids = Ids(answer.read().decode("utf-8", "replace")).ids
        except (OSError, http.client.HTTPException) as e:
            gone = isinstance(e, urllib.error.HTTPError) and e.code in (404, 410)
            if gone:
                errors += len(uses)
            else:
                unread += 1
            for where, _ in uses if gone else uses[:1]:
                report(
                    "error" if gone else "warning",
                    where,
                    f"page {'is gone' if gone else 'could not be read'}: {page} ({e})",
                )
            continue
        for where, anchor in uses:
            if anchor and anchor not in ids:
                errors += 1
                report("error", where, f"no such anchor: {page}#{anchor}")
    print(f"{links} links, {len(pages)} pages, {unread} not read, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
