from pathlib import Path


RAW_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def list_raw_files(raw_dir: str | Path = RAW_DATA_DIR) -> None:
    """Print each file's name, extension, and size in KB."""
    directory = Path(raw_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {directory}")

    print("Name\tType\tSize (KB)")
    for file_path in sorted(directory.iterdir()):
        if file_path.is_file():
            file_type = file_path.suffix.lstrip(".").upper() or "UNKNOWN"
            size_kb = file_path.stat().st_size / 1024
            print(f"{file_path.name}\t{file_type}\t{size_kb:.2f}")
