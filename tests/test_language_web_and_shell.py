"""HTML, stylesheet and shell analysis."""

from __future__ import annotations

import pytest

from tests.language_helpers import analyze


def test_page_loads_local_and_external_files() -> None:
    result = analyze(
        {
            "site/index.html": """
            <html><head>
            <link rel="stylesheet" href="css/main.css?v=2">
            <link rel="icon" href="icon.png">
            <script src="/app.js"></script>
            <script src="https://cdn.example.com/lib.js?key=1"></script>
            <script src="{{ url }}"></script>
            <script>inline()</script>
            </head></html>
            """,
            "site/css/main.css": "",
            "site/app.js": "",
        }
    )
    assert result.imports("site/index.html") == {
        "css/main.css?v=2": "site/css/main.css",
        "/app.js": "site/app.js",
        "https://cdn.example.com/lib.js?key=1": "external cdn.example.com",
    }


def test_script_imports_stylesheet() -> None:
    result = analyze({"a.js": "import './a.css';", "a.css": "a { color: red }"})
    assert result.imports("a.js") == {"./a.css": "a.css"}


def test_css_imports() -> None:
    result = analyze(
        {
            "a.css": """
            @import 'b.css';
            @import url("b.css") screen;
            @import url(b.css);
            /* @import 'gone.css'; */
            @import url(//fonts.example.com/x);
            """,
            "b.css": "",
        }
    )
    assert result.imports("a.css") == {
        "b.css": "b.css",
        "//fonts.example.com/x": "external fonts.example.com",
    }
    assert not result.results["a.css"].parse_status.has_error


def test_scss_modules_and_mixins() -> None:
    result = analyze(
        {
            "main.scss": """
            @use 'sass:math';
            @use 'tools/mix' as m;
            @use 'tools/colors';
            @use 'open' as *;
            // @use 'gone';
            .a {
              @include m.button(1);
              @include plain;
              @include missing;
              color: colors.shade(red);
              width: math.div(4, 2);
              border: rgba(0, 0, 0, 1);
            }
            @mixin outer($x, $y: 2) { @include m.button($x); }
            """,
            "tools/_mix.scss": "@forward 'buttons';",
            "tools/_buttons.scss": "@mixin button($size) { a { b: c } }",
            "tools/_colors.scss": "@function shade($c) { @return darken($c, 10%); }",
            "_open.scss": "@mixin plain { x: y }",
        }
    )
    assert result.imports("main.scss") == {
        "sass:math": "external sass:math",
        "tools/mix": "tools/_mix.scss",
        "tools/colors": "tools/_colors.scss",
        "open": "_open.scss",
    }
    assert result.calls("main.scss") == {
        "m.button": "tools/_buttons.scss::button",
        "plain": "_open.scss::plain",
        "missing": "unresolved",
        "colors.shade": "tools/_colors.scss::shade",
    }
    assert result.kinds("main.scss") == {"outer": "function mixin"}


def test_indented_sass() -> None:
    result = analyze(
        {
            "a.sass": "@import base\n=big($x)\n  font: $x\n  a: b\n.a\n  +big(2)\n  +small\n",
            "_base.sass": "@mixin small\n  font: 1\n",
        }
    )
    assert result.imports("a.sass") == {"base": "_base.sass"}
    assert result.calls("a.sass") == {"big": "a.sass::big", "small": "_base.sass::small"}
    big = result.results["a.sass"].entities[1]
    assert big.source_range == b"=big($x)\n  font: $x\n  a: b\n"


def test_less_mixins() -> None:
    result = analyze(
        {
            "a.less": '@import (reference) "b";\n.box(@w) { width: @w }\n.a {\n  .box(1);\n  .round;\n}\n',
            "b.less": ".round() { border-radius: 1px }",
        }
    )
    assert result.calls("a.less") == {"box": "a.less::box", "round": "b.less::round"}


def test_shell_functions_and_sourced_files() -> None:
    result = analyze(
        {
            "bin/run.sh": """
            source "$(dirname "$0")/lib.sh"
            . ./shared/log.sh
            build() { compile "$1" && log done; }
            build x | log
            echo hi
            ./other.sh
            """,
            "bin/lib.sh": "compile() { echo; }\nfunction log { echo; }",
            "shared/log.sh": "log2() { echo; }",
        }
    )
    assert result.imports("bin/run.sh") == {
        "lib.sh": "bin/lib.sh",
        "./shared/log.sh": "shared/log.sh",
    }
    assert result.calls("bin/run.sh") == {
        "compile": "bin/lib.sh::compile",
        "log": "bin/lib.sh::log",
        "build": "bin/run.sh::build",
        "echo": "unresolved",
        "": "unresolved",
        "dirname": "unresolved",
    }


@pytest.mark.parametrize("path", ['"$DIR/lib.sh"', "/etc/lib.sh", "~/lib.sh"])
def test_unknown_sourced_paths_are_not_guessed(path: str) -> None:
    result = analyze({"run.sh": f"source {path}\nlog", "lib.sh": "log() { echo; }"})
    assert list(result.imports("run.sh").values()) == ["unresolved"]
    assert result.calls("run.sh") == {"log": "unresolved"}
