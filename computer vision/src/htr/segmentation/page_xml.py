"""Lecture / écriture du format PAGE XML pour les polygones de lignes (Phase 5).

PAGE XML est le standard d'encodage de structure de page (eScriptorium, Kraken,
Transkribus). Le brief impose d'exporter, pour chaque ligne, ses coordonnées
spatiales dans ce format (ou ALTO / JSON documenté).

Une "ligne" est un dict : ``{"polygon": [(x, y), ...], "baseline": [...] | None,
"text": str | None}``.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

#: Espace de noms du schéma PAGE 2019.
PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"

Point = tuple[float, float]


def _points_to_str(points: list[Point]) -> str:
    return " ".join(f"{int(round(x))},{int(round(y))}" for x, y in points)


def _str_to_points(text: str) -> list[Point]:
    points: list[Point] = []
    for token in text.split():
        x, y = token.split(",")
        points.append((float(x), float(y)))
    return points


def write_page_xml(
    lines: list[dict],
    image_filename: str,
    width: int,
    height: int,
    out_path: str | Path,
    created: str = "2026-01-01T00:00:00",
) -> Path:
    """Écrit les polygones de lignes dans un fichier PAGE XML.

    Args:
        lines: Liste de dicts ``{"polygon", "baseline"?, "text"?}``.
        image_filename: Nom de l'image source.
        width: Largeur de l'image (px).
        height: Hauteur de l'image (px).
        out_path: Chemin de sortie ``.xml``.
        created: Horodatage ISO (fixe par défaut, pour la reproductibilité).

    Returns:
        Le chemin écrit.
    """
    ET.register_namespace("", PAGE_NS)
    root = ET.Element(f"{{{PAGE_NS}}}PcGts")
    meta = ET.SubElement(root, f"{{{PAGE_NS}}}Metadata")
    ET.SubElement(meta, f"{{{PAGE_NS}}}Creator").text = "htr-catmus-medieval"
    ET.SubElement(meta, f"{{{PAGE_NS}}}Created").text = created
    ET.SubElement(meta, f"{{{PAGE_NS}}}LastChange").text = created

    page = ET.SubElement(
        root, f"{{{PAGE_NS}}}Page",
        {"imageFilename": image_filename, "imageWidth": str(width), "imageHeight": str(height)},
    )
    region = ET.SubElement(page, f"{{{PAGE_NS}}}TextRegion", {"id": "region_0"})
    ET.SubElement(
        region, f"{{{PAGE_NS}}}Coords",
        {"points": _points_to_str([(0, 0), (width, 0), (width, height), (0, height)])},
    )
    for i, line in enumerate(lines):
        text_line = ET.SubElement(region, f"{{{PAGE_NS}}}TextLine", {"id": f"line_{i}"})
        ET.SubElement(text_line, f"{{{PAGE_NS}}}Coords", {"points": _points_to_str(line["polygon"])})
        if line.get("baseline"):
            ET.SubElement(text_line, f"{{{PAGE_NS}}}Baseline", {"points": _points_to_str(line["baseline"])})
        if line.get("text") is not None:
            equiv = ET.SubElement(text_line, f"{{{PAGE_NS}}}TextEquiv")
            ET.SubElement(equiv, f"{{{PAGE_NS}}}Unicode").text = line["text"]

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def read_page_xml(path: str | Path) -> list[dict]:
    """Lit les lignes (polygone, baseline, texte) d'un fichier PAGE XML.

    Args:
        path: Chemin du fichier PAGE XML.

    Returns:
        Liste de dicts ``{"id", "polygon", "baseline", "text"}``.
    """
    root = ET.parse(path).getroot()
    ns = {"p": PAGE_NS}
    lines: list[dict] = []
    for text_line in root.findall(".//p:TextLine", ns):
        coords = text_line.find("p:Coords", ns)
        polygon = _str_to_points(coords.get("points")) if coords is not None else []
        baseline_el = text_line.find("p:Baseline", ns)
        baseline = _str_to_points(baseline_el.get("points")) if baseline_el is not None else None
        unicode_el = text_line.find("p:TextEquiv/p:Unicode", ns)
        text = unicode_el.text if unicode_el is not None else None
        lines.append({"id": text_line.get("id"), "polygon": polygon, "baseline": baseline, "text": text})
    return lines
