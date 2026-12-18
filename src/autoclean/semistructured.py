"""Find the records inside nested JSON or XML files and flatten them into a table.

Record paths:
* JSON uses JSON Pointer syntax (RFC 6901): ``""`` is the document root,
  ``"/data/items"`` is ``doc["data"]["items"]``.
* XML uses the tag path of the record elements, root first:
  ``"/catalog/book"`` means every ``<book>`` directly under ``<catalog>``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from defusedxml import ElementTree as SafeET

_MAX_DEPTH = 12
_XML_NAME = re.compile(r"^[A-Za-z_][\w.\-]*$")
_SCAN_ITEMS = 500


@dataclass
class RecordPath:
    path: str
    label: str
    records: int
    fields: int
    sample_fields: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------- JSON


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _unescape(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_bytes().decode("utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"The file is not valid JSON: {exc.msg} (line {exc.lineno})") from exc


def _json_candidates(node: Any, pointer: str, labels: list[str], out: list[RecordPath], depth: int):
    if depth > _MAX_DEPTH:
        return
    if isinstance(node, list):
        items = node[:_SCAN_ITEMS]
        dicts = [item for item in items if isinstance(item, dict)]
        if items and len(dicts) >= 0.8 * len(items):
            keys: Counter[str] = Counter()
            for item in dicts:
                keys.update(item.keys())
            out.append(
                RecordPath(
                    path=pointer,
                    label=".".join(labels) or "(root)",
                    records=len(node),
                    fields=len(keys),
                    sample_fields=[k for k, _ in keys.most_common(12)],
                )
            )
    elif isinstance(node, dict):
        for key, value in node.items():
            _json_candidates(
                value, f"{pointer}/{_escape(str(key))}", [*labels, str(key)], out, depth + 1
            )


def _resolve_pointer(data: Any, pointer: str) -> Any:
    if pointer in ("", "/"):
        return data
    if not pointer.startswith("/"):
        raise ValueError(f"Record path '{pointer}' must start with '/'.")
    node = data
    for token in pointer[1:].split("/"):
        key = _unescape(token)
        if isinstance(node, dict) and key in node:
            node = node[key]
        elif isinstance(node, list) and key.isdigit() and int(key) < len(node):
            node = node[int(key)]
        else:
            raise ValueError(f"Record path '{pointer}' was not found in the file.")
    return node


def records_to_frame(records: list[Any]) -> pd.DataFrame:
    """Flatten a list of JSON records; nested lists are kept as JSON text."""
    if all(isinstance(r, dict) for r in records):
        df = pd.json_normalize(records, sep=".")
    else:
        df = pd.DataFrame({"value": records})
    for column in df.columns:
        if df[column].map(lambda v: isinstance(v, (list, dict))).any():
            df[column] = df[column].map(
                lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
            )
    return df


# ---------------------------------------------------------------------- XML


def _strip_namespaces(root) -> None:
    for element in root.iter():
        if isinstance(element.tag, str) and "}" in element.tag:
            element.tag = element.tag.split("}", 1)[1]
        for name in list(element.attrib):
            if "}" in name:
                element.attrib[name.split("}", 1)[1]] = element.attrib.pop(name)


def _parse_xml(path: Path):
    try:
        root = SafeET.parse(str(path)).getroot()
    except SafeET.ParseError as exc:
        raise ValueError(f"The file is not valid XML: {exc}") from exc
    _strip_namespaces(root)
    return root


def _xml_candidates(root) -> list[RecordPath]:
    found: dict[str, RecordPath] = {}

    def walk(element, tags: list[str], depth: int):
        if depth > _MAX_DEPTH:
            return
        children = list(element)
        repeated = Counter(child.tag for child in children)
        for tag, count in repeated.items():
            if count < 2:
                continue
            record_tags = [*tags, tag]
            path = "/" + "/".join(record_tags)
            sample = [c for c in children if c.tag == tag][:_SCAN_ITEMS]
            names: Counter[str] = Counter()
            for record in sample:
                names.update(_flatten_xml_element(record).keys())
            existing = found.get(path)
            if existing:
                existing.records += count
            else:
                found[path] = RecordPath(
                    path=path,
                    label=" › ".join(record_tags),
                    records=count,
                    fields=len(names),
                    sample_fields=[k for k, _ in names.most_common(12)],
                )
        for child in children:
            walk(child, [*tags, child.tag], depth + 1)

    walk(root, [root.tag], 0)
    return list(found.values())


def _flatten_xml_element(element) -> dict[str, Any]:
    flat: dict[str, Any] = {}

    def put(key: str, value: Any):
        if key in flat:
            if not isinstance(flat[key], list):
                flat[key] = [flat[key]]
            flat[key].append(value)
        else:
            flat[key] = value

    def walk(node, prefix: str):
        for name, value in node.attrib.items():
            put(f"{prefix}@{name}", value)
        children = list(node)
        text = (node.text or "").strip()
        if not children:
            if text or not node.attrib:
                put(prefix.rstrip(".") or "value", text or None)
            return
        if text:
            put(f"{prefix}#text", text)
        for child in children:
            walk(child, f"{prefix}{child.tag}.")

    for name, value in element.attrib.items():
        put(f"@{name}", value)
    children = list(element)
    text = (element.text or "").strip()
    if not children:
        if text:
            put("value", text)
    else:
        if text:
            put("#text", text)
        for child in children:
            walk(child, f"{child.tag}.")
    return {
        k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in flat.items()
    }


# ------------------------------------------------------------------- public


def find_record_paths(path: str | Path) -> list[RecordPath]:
    """List the places in a JSON/XML file that hold repeating records, best first."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        out: list[RecordPath] = []
        _json_candidates(_load_json(path), "", [], out, 0)
    elif suffix == ".xml":
        out = _xml_candidates(_parse_xml(path))
    else:
        raise ValueError("Record discovery works on .json and .xml files only.")
    return sorted(out, key=lambda c: (c.records * max(c.fields, 1), c.fields), reverse=True)


def flatten(path: str | Path, record_path: str) -> pd.DataFrame:
    """Turn the records found at ``record_path`` into a flat table."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        node = _resolve_pointer(_load_json(path), record_path)
        if isinstance(node, dict):
            node = [node]
        if not isinstance(node, list) or not node:
            raise ValueError(f"No records found at '{record_path or '(root)'}'.")
        return records_to_frame(node)
    if suffix == ".xml":
        root = _parse_xml(path)
        tags = [t for t in record_path.strip("/").split("/") if t]
        if not tags or tags[0] != root.tag or not all(_XML_NAME.match(t) for t in tags):
            raise ValueError(f"Record path '{record_path}' was not found in the file.")
        records = [root] if len(tags) == 1 else root.findall("./" + "/".join(tags[1:]))
        if not records:
            raise ValueError(f"Record path '{record_path}' was not found in the file.")
        return pd.DataFrame([_flatten_xml_element(r) for r in records])
    raise ValueError("Flattening works on .json and .xml files only.")
