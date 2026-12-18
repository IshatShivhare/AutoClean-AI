"""
This module provides functionality to flatten semi-structured data (JSON and XML)
into a pandas DataFrame.

The main function, `flatten_data`, takes a file path and a record path, and
extracts the nested records to create a tabular representation. This is essential
for converting hierarchical data into a format suitable for analysis and machine
learning.
"""
import json
import xml.etree.ElementTree as ET
import pandas as pd
from typing import Any, Dict, List

def _get_nested_value(data: Dict, path: List[str]) -> Any:
    """
    Safely retrieves a value from a nested dictionary using a list of keys.

    Args:
        data: The dictionary to search within.
        path: A list of keys representing the path to the desired value.

    Returns:
        The value found at the specified path, or None if the path is invalid.
    """
    for key in path:
        if isinstance(data, dict) and key in data:
            data = data[key]
        elif isinstance(data, list) and key.isdigit() and int(key) < len(data):
            data = data[int(key)]
        else:
            return None
    return data

def _flatten_xml_element(element: ET.Element) -> Dict:
    """
    Recursively flattens an XML element and its children into a single dictionary.

    This function handles nested elements, attributes, and text content, creating
    a flat key-value structure.

    Args:
        element: The XML element to flatten.

    Returns:
        A dictionary representing the flattened XML element.
    """
    flat_dict = {}

    def _flatten(el: ET.Element, prefix: str = ''):
        # Add attributes with an '@' prefix
        for attr, value in el.attrib.items():
            flat_dict[f"{prefix}{el.tag}@{attr}"] = value
        
        # If the element has no children and has text, it's a simple value
        if not list(el) and el.text and el.text.strip():
            flat_dict[f"{prefix}{el.tag}"] = el.text.strip()
            return

        # Recursively process child elements
        for child in el:
            _flatten(child, f"{prefix}{el.tag}.")

    _flatten(element)
    return flat_dict

def flatten_data(file_path: str, record_path: str) -> pd.DataFrame:
    """
    Flattens a JSON or XML file into a pandas DataFrame.

    Args:
        file_path (str): The path to the file.
        record_path (str): The dot-separated path to the list of records.

    Returns:
        pd.DataFrame: The flattened DataFrame.
    """
    path_parts = record_path.split('.')[1:]  # Remove "root."

    if file_path.lower().endswith('.json'):
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # Manually navigate to the record list to handle empty lists gracefully
        records = _get_nested_value(data, path_parts)

        if records is None:
            raise ValueError(f"Record path '{record_path}' not found in JSON.")

        # If the target data is not a list or is an empty list, return an empty DataFrame
        if not isinstance(records, list) or not records:
            return pd.DataFrame()
            
        # Now, flatten the extracted list of records
        return pd.json_normalize(records)

    elif file_path.lower().endswith('.xml'):
        tree = ET.parse(file_path)
        root = tree.getroot()
        
        # For XML, we need to navigate to the record path manually
        records_element = root
        for part in path_parts:
            records_element = records_element.find(part)
            if records_element is None:
                raise ValueError(f"Record path '{record_path}' not found in XML.")
        
        # Flatten each record element and create a DataFrame
        records = [_flatten_xml_element(el) for el in records_element]
        return pd.DataFrame(records)

    else:
        raise ValueError("Unsupported file type for flattening. Please use JSON or XML.")
