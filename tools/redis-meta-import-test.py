#!/usr/bin/env python3
"""Contract smoke test for redis-meta-import.py.

This intentionally has no pytest dependency; run it directly with Python.
"""

import importlib.util
import json
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent


def load_importer():
    spec = importlib.util.spec_from_file_location("redis_meta_import", TOOLS_DIR / "redis-meta-import.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    importer = load_importer()
    fixture = json.loads((TOOLS_DIR / "redis-meta-contract.json").read_text())
    objects = [(obj["key"], obj["etag"], obj["size"]) for obj in fixture["objects"]]

    hashes = importer.build_hashes(fixture["prefix"], objects)
    actual = {}
    for dir_key, fields in hashes.items():
        hash_fields = dict(fields)
        hash_fields[importer.COMPLETE_FIELD] = str(len(fields))
        actual[importer.redis_key(fixture["bucket"], dir_key)] = hash_fields

    assert actual == fixture["hashes"], f"contract mismatch:\nactual={actual!r}\nexpected={fixture['hashes']!r}"
    print("redis-meta importer contract ok")


if __name__ == "__main__":
    main()
