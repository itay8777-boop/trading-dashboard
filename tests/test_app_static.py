"""בדיקות סטטיות על app.py: כל Output מצביע על id שקיים ב-layout, וכל ערך לשונית שמוחזר קיים."""
import re
from pathlib import Path

SRC = (Path(__file__).resolve().parent.parent / "dashboard" / "app.py").read_text(encoding="utf-8")


def test_outputs_exist_in_layout():
    ids_in_layout = set(re.findall(r'id="([A-Za-z0-9_-]+)"', SRC))
    outputs = set(re.findall(r'Output\("([A-Za-z0-9_-]+)"', SRC))
    missing = sorted(o for o in outputs if o not in ids_in_layout)
    assert not missing, f"Outputs ללא רכיב ב-layout: {missing}"


def test_tab_values_returned_exist():
    tab_values = set(re.findall(r'dcc\.Tab\(label="[^"]+", value="([a-z_]+)"', SRC))
    returned = set(re.findall(r'return [^\n]*?"(tester|editor|catalog|settings|optimize|history|paper|more|audit)"', SRC))
    missing = sorted(v for v in returned if v not in tab_values)
    assert not missing, f"ערכי לשונית שמוחזרים אבל לא קיימים: {missing}"
