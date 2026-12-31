from __future__ import annotations

from gnn.function_history import (
    match_historical_functions,
    parse_historical_python,
    parse_historical_source,
    read_historical_source,
)


def _parsed(language: str, file_path: str, source: str):
    return parse_historical_source(
        source.encode("utf-8"),
        file_path,
        "revision",
        language,
    )


def test_python_extraction_preserves_nested_and_decorator_fingerprints() -> None:
    before = parse_historical_python(
        b"@cache\ndef outer():\n    def inner():\n        return 1\n    return inner()\n",
        "sample.py",
        "before",
    )
    nested_changed = parse_historical_python(
        b"@cache\ndef outer():\n    def inner():\n        return 2\n    return inner()\n",
        "sample.py",
        "after",
    )
    decorator_changed = parse_historical_python(
        b"@memoize\ndef outer():\n    def inner():\n        return 1\n    return inner()\n",
        "sample.py",
        "after",
    )
    before_by_name = {function.entity.name: function for function in before.functions}
    nested_by_name = {
        function.entity.name: function for function in nested_changed.functions
    }
    decorator_by_name = {
        function.entity.name: function for function in decorator_changed.functions
    }

    assert before.language == "python"
    assert before.complete
    assert before_by_name["outer"].executable_fingerprint == nested_by_name[
        "outer"
    ].executable_fingerprint
    assert before_by_name["inner"].executable_fingerprint != nested_by_name[
        "inner"
    ].executable_fingerprint
    assert before_by_name["outer"].executable_fingerprint != decorator_by_name[
        "outer"
    ].executable_fingerprint


def test_python_outer_body_change_does_not_change_nested_fingerprint() -> None:
    before = parse_historical_python(
        b"def outer():\n    def inner():\n        return 1\n    return 2\n",
        "sample.py",
        "before",
    )
    after = parse_historical_python(
        b"def outer():\n    def inner():\n        return 1\n    return 3\n",
        "sample.py",
        "after",
    )
    before_by_name = {function.entity.name: function for function in before.functions}
    after_by_name = {function.entity.name: function for function in after.functions}

    assert before_by_name["outer"].executable_fingerprint != after_by_name[
        "outer"
    ].executable_fingerprint
    assert before_by_name["inner"].executable_fingerprint == after_by_name[
        "inner"
    ].executable_fingerprint


def test_adapters_extract_javascript_typescript_java_kotlin_go_and_rust() -> None:
    samples = (
        (
            "javascript",
            "sample.js",
            "function calculate(value) { return value + 1; }\n",
            "calculate",
            "function",
        ),
        (
            "typescript",
            "sample.ts",
            "function calculate(value: number): number { return value + 1; }\n",
            "calculate",
            "function",
        ),
        (
            "java",
            "Sample.java",
            "class Sample { int calculate(int value) { return value + 1; } }\n",
            "calculate",
            "method",
        ),
        (
            "kotlin",
            "Sample.kt",
            (
                "class Sample {\n"
                "  fun calculate(value: Int): Int {\n"
                "    return value + 1\n"
                "  }\n"
                "}\n"
            ),
            "calculate",
            "method",
        ),
        (
            "go",
            "sample.go",
            "package main\nfunc calculate(value int) int { return value + 1 }\n",
            "calculate",
            "function",
        ),
        (
            "rust",
            "sample.rs",
            "fn calculate(value: i32) -> i32 { value + 1 }\n",
            "calculate",
            "function",
        ),
    )

    for language, path, source, name, entity_type in samples:
        parsed = _parsed(language, path, source)
        function = next(
            item for item in parsed.functions if item.entity.name == name
        )
        assert parsed.complete
        assert parsed.language == language
        assert function.language == language
        assert function.function_type == entity_type
        assert function.kind
        assert function.signature
        assert function.source_range
        assert function.entity.file_path == path
        assert function.entity.end_line >= function.entity.start_line


def test_java_overloads_match_by_signature_and_added_overload_stays_unmatched() -> None:
    before = _parsed(
        "java",
        "Sample.java",
        (
            "class Sample {\n"
            "  int convert(int value) { return value; }\n"
            "  String convert(String value) { return value; }\n"
            "}\n"
        ),
    )
    after = _parsed(
        "java",
        "Sample.java",
        (
            "class Sample {\n"
            "  int convert(int value) { return value; }\n"
            "  String convert(String value) { return value; }\n"
            "  long convert(long value) { return value; }\n"
            "}\n"
        ),
    )

    result = match_historical_functions(before.functions, after.functions)
    assert len(result.matches) == 2
    assert all(match.match_status == "exact_match" for match in result.matches)
    assert len(result.unmatched_after) == 1
    assert result.unmatched_after[0].signature not in {
        function.signature for function in before.functions
    }


def test_java_signature_change_is_heuristically_matched() -> None:
    before = _parsed(
        "java",
        "Sample.java",
        "class Sample { String convert(CharSequence value) { return value.toString(); } }\n",
    )
    after = _parsed(
        "java",
        "Sample.java",
        "class Sample { String convert(String value) { return value.toString(); } }\n",
    )

    result = match_historical_functions(before.functions, after.functions)
    assert len(result.matches) == 1
    assert result.matches[0].match_status == "matched"
    assert result.matches[0].match_score is not None
    assert result.matches[0].before.signature != result.matches[0].after.signature


def test_removed_overload_is_reported_without_matching_other_overload() -> None:
    before = _parsed(
        "java",
        "Sample.java",
        (
            "class Sample {\n"
            "  int convert(int value) { return value; }\n"
            "  String convert(String value) { return value; }\n"
            "}\n"
        ),
    )
    after = _parsed(
        "java",
        "Sample.java",
        "class Sample { int convert(int value) { return value; } }\n",
    )

    result = match_historical_functions(before.functions, after.functions)
    assert len(result.matches) == 1
    assert len(result.unmatched_before) == 1
    assert result.unmatched_before[0].signature != result.matches[0].before.signature


def test_same_language_cross_file_move_matches_but_cross_language_does_not() -> None:
    before = _parsed(
        "javascript",
        "old.js",
        "export function calculate(value) { return value * 3 + 7; }\n",
    )
    moved = _parsed(
        "javascript",
        "new.js",
        "export function calculate(value) { return value * 3 + 7; }\n",
    )
    other_language = _parsed(
        "typescript",
        "new.ts",
        "export function calculate(value: number) { return value * 3 + 7; }\n",
    )

    moved_result = match_historical_functions(before.functions, moved.functions)
    cross_language_result = match_historical_functions(
        before.functions, other_language.functions
    )
    assert len(moved_result.matches) == 1
    assert moved_result.matches[0].before.file_path == "old.js"
    assert moved_result.matches[0].after.file_path == "new.js"
    assert not cross_language_result.matches
    assert len(cross_language_result.unmatched_before) == 1
    assert len(cross_language_result.unmatched_after) == 1


def test_cfamily_partial_member_extraction_remains_ambiguous() -> None:
    before = _parsed(
        "python",
        "extraction/languages/cfamily.py",
        (
            "class _CLinker:\n"
            "    def member(\n"
            "        self,\n"
            "        classes: Iterable[Symbol],\n"
            "        name: str,\n"
            "        *,\n"
            "        inherited_only: bool = False,\n"
            "        seen: frozenset[str] = frozenset(),\n"
            "    ) -> Found:\n"
            "        classes = [item for item in classes if isinstance(item, CodeEntity)]\n"
            "        if not inherited_only and classes:\n"
            "            homes = {self.file_of[item.id].path for item in classes}\n"
            "            own = tuple(\n"
            "                child\n"
            "                for full in dict.fromkeys(full_name(item) for item in classes)\n"
            "                for child in self.by_full_name.get(f\"{full}.{name}\", ())\n"
            "                if not homes.isdisjoint(self.reached(self.file_of[child.id].path))\n"
            "            )\n"
            "            if own:\n"
            "                return own\n"
            "            inherited_only = True\n"
            "        return super().member(classes, name, inherited_only=inherited_only, seen=seen)\n"
        ),
    )
    after = _parsed(
        "python",
        "extraction/languages/cfamily.py",
        (
            "class _CLinker:\n"
            "    def own_members(\n"
            "        self, classes: tuple[CodeEntity, ...], name: str\n"
            "    ) -> tuple[Symbol, ...]:\n"
            "        homes = {self.file_of[item.id].path for item in classes}\n"
            "        return tuple(\n"
            "            child\n"
            "            for full in dict.fromkeys(full_name(item) for item in classes)\n"
            "            for child in self.by_full_name.get(f\"{full}.{name}\", ())\n"
            "            if not homes.isdisjoint(self.reached(self.file_of[child.id].path))\n"
            "        )\n"
        ),
    )

    result = match_historical_functions(before.functions, after.functions)

    assert not result.matches
    assert not result.unmatched_before
    assert not result.unmatched_after
    assert len(result.ambiguous_before) == len(result.ambiguous_after) == 1
    old_candidate = result.ambiguous_before[0]
    new_candidate = result.ambiguous_after[0]
    assert old_candidate.function.entity.name == "member"
    assert new_candidate.function.entity.name == "own_members"
    assert old_candidate.candidates[0].function is new_candidate.function
    assert new_candidate.candidates[0].function is old_candidate.function
    assert old_candidate.candidates[0].match_status == "ambiguous"
    assert new_candidate.candidates[0].match_status == "ambiguous"
    assert "partial extraction" in old_candidate.candidates[0].reason


def test_signature_changed_rename_is_still_matched_when_body_is_whole() -> None:
    before = _parsed(
        "python",
        "sample.py",
        "class Worker:\n"
        "    def old_name(self, value: int) -> int:\n"
        "        return value + 1\n",
    )
    after = _parsed(
        "python",
        "sample.py",
        "class Worker:\n"
        "    def new_name(self, value: float) -> int:\n"
        "        return value + 1\n",
    )

    result = match_historical_functions(before.functions, after.functions)

    assert len(result.matches) == 1
    assert result.matches[0].match_status == "matched"
    assert result.matches[0].before.entity.name == "old_name"
    assert result.matches[0].after.entity.name == "new_name"


def test_duplicate_overloads_remain_ambiguous_with_deterministic_candidates() -> None:
    before = _parsed(
        "java",
        "Sample.java",
        (
            "class Sample {\n"
            "  int convert(int value) { return value + 1; }\n"
            "  int convert(int value) { return value + 1; }\n"
            "}\n"
        ),
    )
    after = _parsed(
        "java",
        "Sample.java",
        (
            "class Sample {\n"
            "  int convert(int value) { return value + 2; }\n"
            "  int convert(int value) { return value + 2; }\n"
            "}\n"
        ),
    )

    first = match_historical_functions(before.functions, after.functions)
    second = match_historical_functions(before.functions, after.functions)
    assert not first.matches
    assert len(first.ambiguous_before) == 2
    assert all(len(item.candidates) == 2 for item in first.ambiguous_before)
    first_candidates = [
        tuple(
            (
                candidate.function.entity.start_line,
                candidate.match_score,
                candidate.match_status,
            )
            for candidate in item.candidates
        )
        for item in first.ambiguous_before
    ]
    second_candidates = [
        tuple(
            (
                candidate.function.entity.start_line,
                candidate.match_score,
                candidate.match_status,
            )
            for candidate in item.candidates
        )
        for item in second.ambiguous_before
    ]
    assert first_candidates == second_candidates


def test_partial_and_unavailable_languages_are_explicit() -> None:
    partial = _parsed(
        "javascript",
        "broken.js",
        "function available(value) { return value; }\nfunction incomplete( {\n",
    )
    ambiguous = parse_historical_source(
        b"int value;",
        "header.h",
        "revision",
        None,
        "ambiguous_language",
    )
    unsupported = parse_historical_source(
        b"program example\nend",
        "example.f90",
        "revision",
        "fortran",
        "unsupported_language",
    )

    assert partial.extraction_status == "partial"
    assert partial.has_syntax_error
    assert any(not function.extraction_complete for function in partial.functions)
    assert ambiguous.extraction_status == "ambiguous"
    assert unsupported.extraction_status == "unsupported"
    assert ambiguous.extraction_errors
    assert unsupported.extraction_errors


def test_scanner_adapter_functions_remain_incomplete_without_tree_sitter_grammar() -> None:
    parsed = _parsed(
        "scss",
        "_mixins.scss",
        "@mixin spacing($size) {\n  margin: $size;\n}\n",
    )

    assert parsed.extraction_status == "partial"
    assert len(parsed.functions) == 1
    assert parsed.functions[0].entity.name == "spacing"
    assert not parsed.functions[0].extraction_complete
    assert parsed.functions[0].fingerprint_error


def test_adapter_extraction_exception_is_explicit(monkeypatch) -> None:
    import gnn.function_history as function_history

    class BrokenAdapter:
        def extract(self, content: bytes, file_path: str, language: str):
            raise RuntimeError("synthetic adapter failure")

    monkeypatch.setattr(function_history, "adapter_for", lambda language: BrokenAdapter())
    parsed = function_history.parse_historical_source(
        b"function calculate() {}",
        "sample.js",
        "revision",
        "javascript",
    )

    assert parsed.extraction_status == "failed"
    assert parsed.extraction_errors == ("RuntimeError: synthetic adapter failure",)


def test_historical_source_reads_the_requested_git_blob_without_checkout(tmp_path) -> None:
    import subprocess

    repository = tmp_path

    def git(*args: str) -> str:
        result = subprocess.run(
            ("git", "-C", str(repository), *args),
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    git("init")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    source_path = repository / "sample.js"
    source_path.write_text(
        "function calculate(value) { return value + 1; }\n",
        encoding="utf-8",
    )
    git("add", "sample.js")
    git("commit", "-m", "add JavaScript source")
    revision = git("rev-parse", "HEAD")
    source_path.write_text(
        "function calculate(value) { return value + 2; }\n",
        encoding="utf-8",
    )

    parsed = read_historical_source(repository, revision, "sample.js", "javascript")

    assert parsed.complete
    assert b"value + 1" in parsed.functions[0].source_range
    assert b"value + 2" not in parsed.functions[0].source_range


def test_empty_candidate_lists_are_unmatched_not_ambiguous() -> None:
    existing = _parsed(
        "go",
        "sample.go",
        "package main\nfunc calculate(value int) int { return value }\n",
    )

    result = match_historical_functions(existing.functions, ())
    assert not result.matches
    assert result.unmatched_before == existing.functions
    assert not result.ambiguous_before
    assert not result.ambiguous_after
