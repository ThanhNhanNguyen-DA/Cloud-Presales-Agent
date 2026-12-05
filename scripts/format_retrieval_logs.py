"""Rebuild a readable .log from retrieval JSONL, without calling any external services.

    python -m scripts.format_retrieval_logs [logs/retrieval.jsonl] [--out logs/retrieval.log]
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from app.retrieval.log_format import format_retrieval_record, readable_log_path


def render_log(source: Path, destination: Path) -> int:
    """Stream records to a temporary file; invalid input leaves the old output intact."""
    if source.resolve() == destination.resolve():
        raise ValueError("Tệp đầu ra phải khác tệp JSONL đầu vào.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    count = 0
    try:
        with source.open(encoding="utf-8") as input_file, tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False,
        ) as output_file:
            temporary = Path(output_file.name)
            for number, line in enumerate(input_file, 1):
                if not line.strip():
                    continue
                try:
                    output_file.write(format_retrieval_record(json.loads(line)))
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    raise ValueError(f"Log không hợp lệ tại dòng {number}: {exc}") from exc
                count += 1
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("logs/retrieval.jsonl"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    destination = args.out or readable_log_path(args.input)
    try:
        count = render_log(args.input, destination)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Đã trình bày {count} lượt truy xuất → {destination}")


if __name__ == "__main__":
    main()
