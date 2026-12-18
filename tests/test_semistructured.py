import json

import pytest

from autoclean.semistructured import find_record_paths, flatten


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_json_root_list(tmp_path):
    path = write(tmp_path, "a.json", json.dumps([{"id": 1, "v": {"x": 2}}, {"id": 2}]))
    paths = find_record_paths(path)
    assert paths[0].path == "" and paths[0].label == "(root)" and paths[0].records == 2
    df = flatten(path, "")
    assert set(df.columns) == {"id", "v.x"}


def test_json_nested_paths_ranked(tmp_path):
    doc = {
        "meta": {"tags": [{"t": 1}, {"t": 2}]},
        "data": {"items": [{"a": i, "b": i * 2, "c": [i]} for i in range(10)]},
    }
    path = write(tmp_path, "b.json", json.dumps(doc))
    best = find_record_paths(path)[0]
    assert best.path == "/data/items"
    assert best.label == "data.items"
    df = flatten(path, best.path)
    assert len(df) == 10
    assert df.loc[3, "c"] == "[3]"


def test_json_key_with_slash(tmp_path):
    path = write(tmp_path, "c.json", json.dumps({"a/b": [{"x": 1}, {"x": 2}]}))
    best = find_record_paths(path)[0]
    assert best.path == "/a~1b"
    assert len(flatten(path, best.path)) == 2


def test_json_bad_path(tmp_path):
    path = write(tmp_path, "d.json", json.dumps({"a": [{"x": 1}]}))
    with pytest.raises(ValueError, match="not found"):
        flatten(path, "/nope")


def test_xml_records_and_attributes(tmp_path):
    xml = """<?xml version="1.0"?>
    <catalog xmlns="urn:books">
      <book id="1"><title>A</title><price currency="USD">10</price><tag>x</tag><tag>y</tag></book>
      <book id="2"><title>B</title><price currency="EUR">12</price></book>
    </catalog>"""
    path = write(tmp_path, "books.xml", xml)
    best = find_record_paths(path)[0]
    assert best.path == "/catalog/book" and best.records == 2
    df = flatten(path, best.path)
    assert df.loc[0, "@id"] == "1"
    assert df.loc[0, "title"] == "A"
    assert df.loc[1, "price"] == "12"
    assert df.loc[0, "price.@currency"] == "USD"
    assert df.loc[0, "tag"] == '["x", "y"]'


def test_xml_odd_record_path_is_a_clear_error(tmp_path):
    path = write(tmp_path, "r.xml", "<root><item>a</item><item>b</item></root>")
    for bad in ("/root/[", "/root/item[@x='1']", "/root/*"):
        with pytest.raises(ValueError, match="not found"):
            flatten(path, bad)


def test_xml_entity_expansion_is_rejected(tmp_path):
    bomb = """<?xml version="1.0"?>
    <!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;">]>
    <root><item>&lol2;</item><item>b</item></root>"""
    path = write(tmp_path, "bomb.xml", bomb)
    with pytest.raises(Exception, match=r"(?i)entit"):
        find_record_paths(path)
