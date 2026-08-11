from pathlib import Path


def load_instructions_file(file_path: str) -> str:
    """
    Load a text file and return its contents.
    """
    return Path(file_path).read_text(encoding="utf-8")