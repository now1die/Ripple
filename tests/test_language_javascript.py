"""JavaScript and TypeScript analysis."""

from __future__ import annotations

import pytest

from tests.language_helpers import analyze


def test_declarations() -> None:
    result = analyze(
        {
            "a.tsx": """
            export abstract class Cart extends Base implements Saved {
              run = () => {};
              static make() {}
              constructor() { super(); }
            }
            interface Saved { save(): void }
            enum Mode { On }
            namespace Tools { export function fix() {} }
            const Page = memo(() => <Cart/>);
            const cast = ((x) => x) as Fn;
            const object = { go() {}, stop: () => {} };
            Old.prototype.move = function () {};
            """
        }
    )
    assert result.kinds("a.tsx") == {
        "Cart": "class class",
        "Cart.run": "method method",
        "Cart.make": "method method",
        "Cart.constructor": "method constructor",
        "Saved": "class interface",
        "Saved.save": "method method",
        "Mode": "class enum",
        "Tools.fix": "function function",
        "Page": "function function",
        "cast": "function function",
        "go": "function function",
        "stop": "function function",
        "Old.move": "method method",
    }


@pytest.mark.parametrize(
    ("statement", "call", "target"),
    [
        ("import { add } from './lib'", "add()", "src/lib.ts::add"),
        ("import { add as plus } from './lib.js'", "plus()", "src/lib.ts::add"),
        ("import run from './lib'", "run()", "src/lib.ts::main"),
        ("import * as lib from './lib'", "lib.add()", "src/lib.ts::add"),
        ("import { add } from './folder'", "add()", "src/lib.ts::add"),
        ("import { lib } from './folder'", "lib.add()", "src/lib.ts::add"),
        ("import { add } from '@/lib'", "add()", "src/lib.ts::add"),
        ("import { add } from 'shop'", "add()", "src/lib.ts::add"),
        ("const { add } = require('./lib')", "add()", "src/lib.ts::add"),
        ("const add = require('./lib').add", "add()", "src/lib.ts::add"),
        ("const lib = require('./old')", "lib.start()", "src/old.js::start"),
        ("const One = require('./one')", "new One()", "src/one.js::One"),
        ("import { same } from './lib'", "same()", "src/lib.ts::add"),
        ("import { add } from 'other'", "add()", "unresolved"),
        ("import { missing } from './lib'", "missing()", "unresolved"),
        ("import { LIMIT } from './lib'", "LIMIT()", "unresolved"),
    ],
)
def test_imports_lead_to_definitions(statement: str, call: str, target: str) -> None:
    result = analyze(
        {
            "package.json": '{"name": "shop", "main": "dist/gone.js", "source": "src/lib.ts"}',
            "tsconfig.json": '{"compilerOptions": {"paths": {"@/*": ["./src/*",],}}} // x',
            "src/lib.ts": """
            export function add() {}
            export default function main() {}
            export const LIMIT = 3;
            export const same = add;
            """,
            "src/folder/index.ts": """
            export * from '../lib';
            export * as lib from '../lib';
            """,
            "src/old.js": "function start() {}\nmodule.exports = { start };",
            "src/one.js": "module.exports = class One {};",
            "src/use.ts": f"{statement};\n{call};",
        }
    )
    assert list(result.calls("src/use.ts").values()) == [target]


def test_import_targets() -> None:
    result = analyze(
        {
            "a.ts": """
            import { LIMIT } from './b';
            import './style.css';
            import fs from 'node:fs';
            import { x } from '@scope/pkg/deep';
            import { gone } from './gone';
            """,
            "b.ts": "export const LIMIT = 1;",
        }
    )
    assert result.imports("a.ts") == {
        "./b:LIMIT": "b.ts",
        "./style.css": "unresolved",
        "node:fs:default": "external fs",
        "@scope/pkg/deep:x": "external @scope/pkg",
        "./gone:gone": "unresolved",
    }


def test_calls_through_types_and_inheritance() -> None:
    result = analyze(
        {
            "base.ts": "export class Base { log() {} save() {} }",
            "a.ts": """
            import { Base } from './base';
            class Api { get() {} }
            export class Cart extends Base {
              constructor(private api: Api) { super(); }
              save() { super.save(); }
              run(other: Cart) { this.log(); this.save(); this.api.get(); other.run(other); this.gone(); }
            }
            const cart = new Cart();
            cart.log();
            """,
        }
    )
    assert result.bases("a.ts") == {"Cart < Base": "base.ts::Base"}
    assert result.calls("a.ts") == {
        "super": "unresolved",
        "super.save": "base.ts::Base.save",
        "this.log": "base.ts::Base.log",
        "this.save": "a.ts::Cart.save",
        "this.api.get": "a.ts::Api.get",
        "other.run": "a.ts::Cart.run",
        "this.gone": "unresolved",
        "Cart": "a.ts::Cart",
        "cart.log": "base.ts::Base.log",
    }


@pytest.mark.parametrize(
    "source",
    [
        "function f(add) { add(); }",
        "function f() { const add = other(); add(); }",
        "function f({ add }) { add(); }",
        "function f() { for (const add of list) { add(); } }",
        "class A extends Unknown { f() { this.add(); } }",
        "class A extends mix(B) { f() { this.add(); } }",
        "list.map((add) => add());",
        "make().add();",
    ],
)
def test_names_that_mean_something_else_are_not_linked(source: str) -> None:
    result = analyze({"a.js": f"function add() {{}}\n{source}"})
    assert "a.js::add" not in result.calls("a.js").values()


def test_two_definitions_are_ambiguous() -> None:
    result = analyze(
        {
            "a.js": "export function f() {}",
            "b.js": "export function f() {}",
            "all.js": "export * from './a'; export * from './b';",
            "use.js": "import { f } from './all';\nf();",
        }
    )
    assert result.calls("use.js") == {"f": "ambiguous"}


def test_two_classes_with_one_name_are_ambiguous() -> None:
    result = analyze({"a.js": "class A {}\nclass A {}\nclass B extends A {}\nnew A();"})
    assert result.calls("a.js") == {"A": "ambiguous"}
    assert result.bases("a.js") == {"B < A": "ambiguous"}


def test_circular_exports_end() -> None:
    result = analyze(
        {
            "a.js": "export * from './b'; export { x } from './b';",
            "b.js": "export * from './a'; export { x } from './a';",
            "use.js": "import { x } from './a'; x();\nconst p = q; const q = p; p();",
        }
    )
    assert result.calls("use.js") == {"x": "unresolved", "p": "unresolved"}


def test_components_are_calls() -> None:
    result = analyze(
        {
            "Cart.jsx": "export default function Cart() {}",
            "App.jsx": "import Cart from './Cart';\nconst App = () => <div><Cart size={1}/></div>;",
        }
    )
    assert result.calls("App.jsx") == {"Cart": "Cart.jsx::Cart"}


def test_finds_tests_and_what_they_call() -> None:
    result = analyze(
        {
            "sum.js": "export const sum = () => 1;",
            "sum.test.js": """
            import { sum } from './sum';
            describe('sum', () => {
              it('adds', async () => { expect(sum()).toBe(1); });
              it.each([1])('takes %s', (n) => { sum(n); });
            });
            test('alone', () => {});
            """,
        }
    )
    assert result.tests("sum.test.js") == {"sum.adds", "sum.takes %s", "alone"}
    sources = {
        result.label(item.source_entity_id)
        for item in result.relationships("sum.test.js", "CALLS")
        if item.target_entity_id
    }
    assert sources == {"sum.test.js::sum.adds", "sum.test.js::sum.takes %s"}


def test_syntax_error_is_reported() -> None:
    result = analyze({"a.ts": "function ok() {}\nclass { ((("})
    assert result.results["a.ts"].parse_status.has_error


def test_deeply_nested_code() -> None:
    result = analyze({"a.js": "f(" * 5000 + ")" * 5000})
    assert len(result.relationships("a.js", "CALLS")) == 5000


def test_this_in_a_callback_is_not_the_class() -> None:
    source = """class A {{
        f() {{}}
        m(xs) {{ xs.forEach({callback}); }}
    }}"""
    for callback, target in {
        "() => this.f()": "a.js::A.f",
        "function () { this.f(); }": "unresolved",
        "function () { return () => this.f(); }": "unresolved",
    }.items():
        found = analyze({"a.js": source.format(callback=callback)}).calls("a.js")
        assert found["this.f"] == target, callback
