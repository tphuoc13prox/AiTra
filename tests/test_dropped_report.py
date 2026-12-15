"""The check of FT-2's drop on the original dev sets: the sample and the two skills it counts."""

from __future__ import annotations

from aitra.parser import dropped_report as dr


def test_sample_holds_only_dropped_pairs_that_ft2_misses():
    x = {f"t{i:03}": {"kept": i % 3 == 0, "ft2": float(i % 2)} for i in range(400)}
    ids = dr.draw(x)
    assert len(set(ids)) == dr.N and ids == dr.draw(dict(reversed(x.items())))
    assert all(not x[i]["kept"] and not x[i]["ft2"] for i in ids)


def test_rest_to_some_is_not_the_whole_group():
    rec = lambda d: {"truth": {"people": ["An", "Bình", "Chi"], "default_people": d}}  # noqa: E731
    assert dr.rest_to_some(rec(["An", "Bình"]))
    assert not dr.rest_to_some(rec(None)) and not dr.rest_to_some(rec(["Chi", "An", "Bình"]))
