"""Tests de la Phase 5a : géométrie (IoU) et PAGE XML — cas connus."""

import pytest

from htr.segmentation.geometry import mean_best_iou, polygon_in_bounds, polygon_iou
from htr.segmentation.page_xml import read_page_xml, write_page_xml

SQUARE = [(0, 0), (2, 0), (2, 2), (0, 2)]


# --- IoU -----------------------------------------------------------------

def test_iou_identical():
    assert polygon_iou(SQUARE, SQUARE) == pytest.approx(1.0)


def test_iou_disjoint():
    other = [(10, 10), (12, 10), (12, 12), (10, 12)]
    assert polygon_iou(SQUARE, other) == 0.0


def test_iou_half_overlap():
    # Deux carrés 2x2 décalés de 1 en x : intersection 1x2=2, union 4+4-2=6.
    b = [(1, 0), (3, 0), (3, 2), (1, 2)]
    assert polygon_iou(SQUARE, b) == pytest.approx(2 / 6)


# --- bornes --------------------------------------------------------------

def test_polygon_in_bounds():
    assert polygon_in_bounds(SQUARE, width=2, height=2) is True


def test_polygon_out_of_bounds():
    assert polygon_in_bounds([(0, 0), (5, 0), (5, 5), (0, 5)], width=4, height=4) is False


# --- IoU moyen -----------------------------------------------------------

def test_mean_best_iou_perfect_match():
    ref = [SQUARE]
    pred = [[(10, 10), (12, 10), (12, 12), (10, 12)], SQUARE]  # 2e prédit = la réf
    assert mean_best_iou(pred, ref) == pytest.approx(1.0)


def test_mean_best_iou_empty_reference():
    assert mean_best_iou([SQUARE], []) == 0.0


# --- PAGE XML round-trip -------------------------------------------------

def test_page_xml_roundtrip(tmp_path):
    lines = [
        {"polygon": [(10, 10), (100, 10), (100, 30), (10, 30)], "text": "abc", "baseline": [(10, 28), (100, 28)]},
        {"polygon": [(10, 40), (120, 40), (120, 60), (10, 60)], "text": "déf", "baseline": None},
    ]
    out = tmp_path / "page.xml"
    write_page_xml(lines, image_filename="p.jpg", width=200, height=100, out_path=out)

    read = read_page_xml(out)
    assert len(read) == 2
    assert read[0]["polygon"] == [(10, 10), (100, 10), (100, 30), (10, 30)]
    assert read[0]["text"] == "abc"
    assert read[0]["baseline"] == [(10, 28), (100, 28)]
    assert read[1]["text"] == "déf"
    assert read[1]["baseline"] is None


def test_page_xml_is_valid_xml(tmp_path):
    out = write_page_xml(
        [{"polygon": [(0, 0), (10, 0), (10, 5), (0, 5)], "text": "x"}],
        image_filename="p.jpg", width=10, height=5, out_path=tmp_path / "p.xml",
    )
    content = out.read_text(encoding="utf-8")
    assert "PcGts" in content
    assert "schema.primaresearch.org/PAGE" in content
