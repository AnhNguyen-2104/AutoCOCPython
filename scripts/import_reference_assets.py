import argparse
from pathlib import Path

from autococ.assets.importer import AssetImporter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", default=Path("assets"), type=Path)
    arguments = parser.parse_args()
    manifest = AssetImporter().import_from(arguments.source, arguments.destination)
    print(f"Imported {len(manifest.files)} approved files")


if __name__ == "__main__":
    main()
