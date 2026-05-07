"""
pipeline/utils.py
-----------------
Shared helpers used across pipeline modules.
"""


def print_banner(title: str, width: int = 60):
    """Print a formatted section banner."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_section(label: str, message: str):
    """Print a labelled log line, e.g. [Loader] Found 5 PDF files."""
    print(f"[{label}] {message}")
