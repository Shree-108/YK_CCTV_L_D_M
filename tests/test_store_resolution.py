"""Store resolution from config/store_config.json (garbage_export.resolve_store / daily_csv._store)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.services import daily_csv as dc
from backend.services import garbage_export as ge

ROOT = Path(__file__).resolve().parents[1]


def cfg(tmp_path: Path, stores: list[dict], default: str | None = None) -> Path:
    p = tmp_path / "store_config.json"
    doc = {"schema_version": 1, "stores": stores}
    if default is not None:
        doc["default_store"] = default
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


CART50 = {"storeKey": "cart_50", "storeName": "", "cart_id": 50, "camera_ids": []}
STORE12 = {"storeKey": "store_12", "storeName": "Store Twelve", "cart_id": 12, "camera_ids": ["CAM_A"]}


def test_project_config_maps_to_cart_50():
    st, how = ge.resolve_store(ROOT / "config/store_config.json", None, None)
    assert (st.key, st.cart_id, st.name, how) == ("cart_50", 50, "", "default")
    s = SimpleNamespace(store_config=ROOT / "config/store_config.json")
    assert dc._store(s, None, "") == ("cart_50", "50", "")


def test_priority_supplied_then_camera_then_default(tmp_path):
    p = cfg(tmp_path, [CART50, STORE12], default="cart_50")
    assert ge.resolve_store(p, "store_12", None)[0].key == "store_12"        # explicitly supplied, configured
    assert ge.resolve_store(p, None, "CAM_A") == (ge.resolve_store(p, "store_12", None)[0], "camera")
    assert ge.resolve_store(p, "cart_50", "CAM_A")[1] == "supplied"          # an explicit store is never overridden
    assert ge.resolve_store(p, None, None)[1] == "default"
    assert ge.resolve_store(p, "not_configured", None)[0].key == "cart_50"   # no VALID store supplied -> default
    assert ge.resolve_store(p, None, "CAM_UNKNOWN")[0].key == "cart_50"


def test_without_default_unresolved_stays_unassigned(tmp_path):
    p = cfg(tmp_path, [STORE12])
    assert ge.resolve_store(p, None, None) == (None, "unresolved")
    assert dc._store(SimpleNamespace(store_config=p), None, "") == (dc.UNASSIGNED, "", "")
    p2 = cfg(tmp_path, [STORE12], default="cart_99")                         # default must be a listed store
    assert ge.resolve_store(p2, None, None) == (None, "unresolved")


def test_placeholders_are_still_refused_and_strict_mode_unchanged(tmp_path):
    p = cfg(tmp_path, [{"storeKey": "REPLACE_WITH_S3_STORE_FOLDER", "storeName": "REPLACE_WITH_STORE_NAME",
                        "cart_id": None, "camera_ids": ["REPLACE_WITH_CAMERA_ID"]}], default="cart_50")
    assert ge.resolve_store(p, None, None) == (None, "unresolved")
    p = cfg(tmp_path, [CART50], default="cart_50")
    with pytest.raises(ge.StoreConfigError):                                 # importer export: name + cameras needed
        ge.load_store_config(p)
    assert ge.load_store_config(p, partial=True)["cart_50"].cart_id == 50
