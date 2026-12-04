"""Use the same clean URL for each page, legacy redirect, and sitemap entry."""

import sys
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from urllib.parse import quote


def set_page_url(site_dir: Path, index: Path, url: str) -> None:
    target = escape(url, quote=True)
    canonical = f'<link rel="canonical" href="{target}">'
    document = index.read_text(encoding="utf-8")
    if canonical not in document:
        head, end, body = document.partition("</head>")
        if not end:
            raise ValueError(f"Missing </head> in {index}")
        index.write_text(f"{head}{canonical}\n{end}{body}", encoding="utf-8")

    # markdown-pages also emits a sibling .html copy for legacy article URLs.
    legacy = index.parent.with_name(index.parent.name + ".html")
    if index.parent != site_dir and legacy.is_file():
        legacy.write_text(f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>文章已迁移</title>
{canonical}
<script>location.replace(document.querySelector('link[rel=canonical]').href + location.search + location.hash)</script>
<meta http-equiv="refresh" content="0; url={target}">
</head><body><a href="{target}">前往文章</a></body></html>
""", encoding="utf-8")


def build_sitemap(site_dir: Path) -> None:
    site_dir = site_dir.resolve()
    origin = "https://" + (site_dir / "CNAME").read_text().strip()
    root = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    for index in sorted(site_dir.rglob("index.html")):
        directory = index.parent.relative_to(site_dir)
        path = "/" if not directory.parts else f"/{quote(directory.as_posix())}/"
        url = origin + path
        set_page_url(site_dir, index, url)
        ET.SubElement(ET.SubElement(root, "url"), "loc").text = url

    ET.indent(root)
    ET.ElementTree(root).write(site_dir / "sitemap.xml", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    build_sitemap(Path(sys.argv[1]))
