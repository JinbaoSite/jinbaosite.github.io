"""Build a sitemap from the clean URLs emitted by markdown-pages."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote


def build_sitemap(site_dir: Path) -> None:
    origin = "https://" + (site_dir / "CNAME").read_text().strip()
    root = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    for index in sorted(site_dir.rglob("index.html")):
        directory = index.parent.relative_to(site_dir)
        path = "/" if not directory.parts else f"/{quote(directory.as_posix())}/"
        ET.SubElement(ET.SubElement(root, "url"), "loc").text = origin + path

    ET.indent(root)
    ET.ElementTree(root).write(site_dir / "sitemap.xml", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    build_sitemap(Path(sys.argv[1]))
