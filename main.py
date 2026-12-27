"""Entry point for the EvoMind repository analysis application."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence

from extraction.secret_redaction import redact_text
from ingestion.pipeline import RepositoryAnalysisError, analyze_repository
from ingestion.repository_loader import RepositoryLoadError


def main(argv: Sequence[str] | None = None) -> int:
    """Run repository analysis from the command line."""
    argument_parser = argparse.ArgumentParser(
        description="Analyze the tracked source files of a Git repository."
    )
    argument_parser.add_argument(
        "repository_path",
        help="path to the target Git working tree",
    )
    arguments = argument_parser.parse_args(argv)

    try:
        result = analyze_repository(arguments.repository_path)
    except (RepositoryAnalysisError, RepositoryLoadError) as error:
        print(str(error), file=sys.stderr)
        return 1

    languages = Counter(file.detection.language for file in result.analyzed_files)
    entity_count = sum(
        len(extraction.entities) for extraction in result.extraction_results
    )
    relationship_count = sum(
        len(extraction.relationships)
        for extraction in result.extraction_results
    )
    files_with_syntax_errors = sum(
        file.extraction_result.parse_status.has_error and file.failure is None
        for file in result.analyzed_files
    )

    print(f"Commit: {result.commit_hash}")
    print(f"Tracked files: {len(result.files)}")
    print(f"Files analyzed: {len(result.analyzed_files)}")
    for language, count in sorted(languages.items()):
        print(f"  {language}: {count}")
    print(f"Entities: {entity_count}")
    print(f"Relationships: {relationship_count}")
    print(f"Files with syntax errors: {files_with_syntax_errors}")
    if result.failed_files:
        print(f"Files that could not be analyzed: {len(result.failed_files)}")
        for file in result.failed_files:
            print(f"  {file.file_path}: {redact_text(str(file.failure))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
