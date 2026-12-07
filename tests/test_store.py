"""Store tests: pure storage and similarity math, no model involved."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semcache.store import Store  # noqa: E402


def v(x, y, z=0.0):
    vec = np.array([x, y, z], dtype=np.float32)
    return vec / np.linalg.norm(vec)


def test_nearest_returns_closest():
    s = Store()
    s.add("a", "ra", v(1, 0), "m")
    s.add("b", "rb", v(0, 1), "m")
    entry, sim = s.nearest(v(1, 0.1))
    assert entry.prompt == "a"
    assert 0.99 < sim <= 1.0
    s.close()


def test_nearest_on_empty_store():
    s = Store()
    assert s.nearest(v(1, 0)) is None
    s.close()


def test_ttl_excludes_old_entries():
    s = Store()
    s.add("old", "r", v(1, 0), "m")
    s.add("new", "r", v(0, 1), "m")
    rows = s._all_entries()
    old_created = rows[0].created_at
    # pretend "now" is far in the future for the first entry only
    result = s.nearest(v(1, 0), ttl_seconds=10, now=old_created + 100)
    # both entries expired relative to that "now" -> None
    assert result is None
    result = s.nearest(v(1, 0), ttl_seconds=10, now=old_created + 5)
    assert result is not None and result[0].prompt == "old"
    s.close()


def test_count_and_clear():
    s = Store()
    s.add("a", "ra", v(1, 0), "m")
    s.add("b", "rb", v(0, 1), "m")
    assert s.count() == 2
    s.clear()
    assert s.count() == 0
    s.close()


def test_survives_reopen(tmp_path):
    db = str(tmp_path / "s.db")
    s = Store(db)
    s.add("a", "ra", v(1, 0), "m")
    s.close()
    s2 = Store(db)
    assert s2.count() == 1
    assert s2.nearest(v(1, 0))[0].prompt == "a"
    s2.close()
