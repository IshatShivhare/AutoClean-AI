"""
This module is responsible for discovering the schema of semi-structured data files,
specifically JSON and XML.

It provides functions to parse these files and generate a hierarchical dictionary
that represents the structure, data types, and nesting of the data. This schema
is then used to suggest flattening strategies to the user.
"""
import json
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Union

def _get_type(value: Any) -> str:
    """
    Determines the data type of a given value and returns it as a string.

    Args:
        value: The value to determine the type of.

    Returns:
        A string representing the data type (e.g., "object", "list", "string").
    """
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "list"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "float"
    if isinstance(value, bool):
        return "boolean"
    return "unknown"

def _parse_json_schema(data: Union[Dict, List], path: str = "root") -> Dict:
    """
    Recursively builds a schema from a Python dictionary or list.

    This function traverses the data structure and creates a nested dictionary
    that describes the name, path, type, and children of each element.

    Args:
        data: The dictionary or list to parse.
        path: The current path in the data structure, used for tracking nesting.

    Returns:
        A dictionary representing the schema of the input data.
    """
    schema = {"name": path.split('.')[-1], "path": path, "type": _get_type(data), "children": []}
    
    if isinstance(data, dict):
        for key, value in data.items():
            schema["children"].append(_parse_json_schema(value, f"{path}.{key}"))
    elif isinstance(data, list):
        # For lists, analyze the first element to infer the structure of the rest
        # Safely handle empty lists
        if data:
            schema["children"].append(_parse_json_schema(data[0], f"{path}[0]"))
        
    return schema

def _et_to_dict(t):
    """
    Converts an XML ElementTree object to a Python dictionary.

    This helper function is used to transform XML data into a format that can be
    processed by the `_parse_json_schema` function.

    Args:
        t: The ElementTree element to convert.

    Returns:
        A dictionary representation of the XML element.
    """
    d = {t.tag: {} if t.attrib else None}
    children = list(t)
    if children:
        dd = {}
        for dc in children:
            d_dc = _et_to_dict(dc)
            tag = next(iter(d_dc))
            if tag in dd:
                if not isinstance(dd[tag], list):
                    dd[tag] = [dd[tag]]
                dd[tag].append(d_dc[tag])
            else:
                dd[tag] = d_dc[tag]
        d = {t.tag: dd}
    if t.attrib:
        d[t.tag].update(('@' + k, v) for k, v in t.attrib.items())
    if t.text and t.text.strip():
        if d[t.tag] is not None:
            d[t.tag]['#text'] = t.text
        else:
            d[t.tag] = t.text
    return d

def discover_schema(file_path: str) -> Dict:
    """
    Parses a JSON or XML file and returns its schema.

    Args:
        file_path (str): The path to the file.

    Returns:
        dict: A dictionary representing the schema of the file.
    """
    if file_path.lower().endswith('.json'):
        with open(file_path, 'r') as f:
            data = json.load(f)
        return _parse_json_schema(data)
    elif file_path.lower().endswith('.xml'):
        tree = ET.parse(file_path)
        root = tree.getroot()
        xml_dict = _et_to_dict(root)
        return _parse_json_schema(xml_dict)
    else:
        raise ValueError("Unsupported file type for schema discovery. Please use JSON or XML.")
