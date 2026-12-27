"""Kotlin, C# and PHP analysis."""

from __future__ import annotations

import pytest

from tests.language_helpers import analyze


def test_kotlin() -> None:
    main = "src/main/kotlin/shop/Cart.kt"
    store = "src/main/kotlin/shop/db/Store.kt"
    old = "src/main/java/shop/Old.java"
    result = analyze(
        {
            main: """
            package shop

            import shop.db.Store
            import shop.db.fix
            import shop.db.sync as syncNow
            import kotlin.math.max

            class Cart(private val store: Store, size: Int = 1) : Base(size), Runnable {
                val other = Store.open()

                override fun run() {
                    store.save(1)
                    store.save(1, 2, 3)
                    other.close()
                    store?.close()
                    store!!.fix()
                    log("x")
                    Old().help()
                    Cart.make()
                    items.forEach { it.run() }
                    items.map { store -> store.close() }
                    with(store) { }
                    max(1, 2)
                }

                companion object {
                    fun make(): Cart = Cart(Store())
                }
            }
            """,
            "src/main/kotlin/shop/Base.kt": """
            package shop

            open class Base(n: Int) {
                fun log(text: String) {}
            }
            """,
            store: """
            package shop.db

            class Store {
                fun save(id: Int, now: Boolean = true) {}
                fun close() {}
                companion object {
                    fun open() = Store()
                }
            }

            fun Store.fix() {}
            fun sync() {}
            """,
            old: "package shop; public class Old { void help() { new Cart(null, 1); } }",
        }
    )
    assert result.kinds(store) == {
        "Store": "class class",
        "Store.save": "method method",
        "Store.close": "method method",
        "Store.open": "method method",
        "Store.fix": "method extension",
        "sync": "function function",
    }
    assert result.bases(main) == {
        "Cart < Base": "src/main/kotlin/shop/Base.kt::Base",
        "Cart < Runnable": "unresolved",
    }
    assert result.imports(main) == {
        "shop.db.Store": f"{store}::Store",
        "shop.db.fix": f"{store}::Store.fix",
        "shop.db.sync": f"{store}::sync",
        "kotlin.math.max": "external kotlin.math",
    }
    calls = {
        item.attributes["call_expression"].splitlines()[0]: result.label(item.target_entity_id)
        for item in result.relationships(main, "CALLS")
    }
    assert calls["store.save(1)"] == f"{store}::Store.save"
    assert calls["store.save(1, 2, 3)"] is None
    assert calls["other.close()"] == f"{store}::Store.close"
    assert calls["store!!.fix()"] == f"{store}::Store.fix"
    assert calls['log("x")'] == "src/main/kotlin/shop/Base.kt::Base.log"
    assert calls["Old()"] == f"{old}::Old"
    assert calls["Cart.make()"] == f"{main}::Cart.make"
    assert calls["it.run()"] is None
    assert calls["max(1, 2)"] is None
    assert [
        result.label(item.target_entity_id)
        for item in result.relationships(main, "CALLS")
        if item.attributes["call_expression"] == "store.close()"
    ] == [None]  # The parameter of the block, not the field.
    assert result.calls(old) == {"Cart": f"{main}::Cart"}


def test_kotlin_tests_and_generic_calls() -> None:
    result = analyze(
        {
            "src/test/kotlin/ATest.kt": """
            class ATest {
                @Test
                fun `adds two`() {
                    make<Int>(1)
                }
            }

            fun <T> make(x: T) {}
            """
        }
    )
    assert result.tests("src/test/kotlin/ATest.kt") == {"ATest.adds two"}
    assert result.calls("src/test/kotlin/ATest.kt") == {"make": "src/test/kotlin/ATest.kt::make"}


def test_csharp() -> None:
    result = analyze(
        {
            "src/Shop/Shop.csproj": "<Project/>",
            "src/Shop/Usings.cs": "global using Shop.Db;",
            "src/Shop/Cart.cs": """
            using System;
            using static Shop.Tools.Fixer;
            using Alias = Shop.Tools.Fixer;

            namespace Shop.Carts;

            public partial class Cart : Base, IDisposable
            {
                private readonly Store _store = new();
                public Store Other { get; set; }

                public async Task Run(Store given)
                {
                    _store.Save(1);
                    this.Other?.Save(1, 2);
                    base.Log("x");
                    Log("y");
                    Later();
                    Fix();
                    Alias.Fix();
                    Shop.Tools.Fixer.Fix();
                    given.Extend(3);
                    var made = await Store.OpenAsync();
                    made.Close();
                    Console.WriteLine(nameof(Run));
                    items.Select(given => given.Close());
                    void Later() { }
                }
            }
            """,
            "src/Shop/Cart.Part.cs": """
            namespace Shop.Carts
            {
                public partial class Cart { void Part() { Run(null); } }
                public class Base { protected void Log(string text) { } }
            }
            """,
            "src/Shop/Store.cs": """
            namespace Shop.Db;

            public class Store
            {
                public void Save(int id, bool now = true) { }
                public void Close() { }
                public static async Task<Store> OpenAsync() => new Store();
            }

            public static class StoreExtensions
            {
                public static void Extend(this Store store, int by) { }
            }
            """,
            "src/Shop/Fixer.cs": "namespace Shop.Tools { static class Fixer { public static void Fix() { } } }",
        }
    )
    cart, store = "src/Shop/Cart.cs", "src/Shop/Store.cs"
    assert result.calls(cart) == {
        "Store": f"{store}::Shop.Db.Store",
        "_store.Save": f"{store}::Shop.Db.Store.Save",
        "this.Other.Save": f"{store}::Shop.Db.Store.Save",
        "super.Log": "src/Shop/Cart.Part.cs::Shop.Carts.Base.Log",
        "Log": "src/Shop/Cart.Part.cs::Shop.Carts.Base.Log",
        "Later": f"{cart}::Shop.Carts.Cart.Run.Later",
        "Fix": "src/Shop/Fixer.cs::Shop.Tools.Fixer.Fix",
        "Alias.Fix": "src/Shop/Fixer.cs::Shop.Tools.Fixer.Fix",
        "Shop.Tools.Fixer.Fix": "src/Shop/Fixer.cs::Shop.Tools.Fixer.Fix",
        "given.Extend": f"{store}::Shop.Db.StoreExtensions.Extend",
        "Store.OpenAsync": f"{store}::Shop.Db.Store.OpenAsync",
        "made.Close": f"{store}::Shop.Db.Store.Close",
        "Console.WriteLine": "unresolved",
        "items.Select": "unresolved",
        "given.Close": "unresolved",
    }
    assert result.calls("src/Shop/Cart.Part.cs") == {"Run": f"{cart}::Shop.Carts.Cart.Run"}
    assert result.imports(cart) == {
        "System": "external System",
        "Shop.Tools.Fixer": "src/Shop/Fixer.cs::Shop.Tools.Fixer",
    }


def test_csharp_generic_types_are_different_types() -> None:
    result = analyze(
        {
            "Directory.Build.props": '<Project><Using Include="Lib" /></Project>',
            "Lib.cs": """
            namespace Lib;
            public class Box { public void Open() { } }
            public class Box<T> : Box { public void Fill<X>(T item) { } }
            """,
            "Use.cs": """
            class Use {
                Box<Dictionary<string, (int, int)>> full;
                void Run() { full.Fill<int>(1); full.Open(); new Box(); new Box<int>(); }
            }
            """,
        }
    )
    assert result.bases("Lib.cs") == {"Lib.Box < Box": "Lib.cs::Lib.Box"}
    assert result.calls("Use.cs") == {
        "full.Fill": "Lib.cs::Lib.Box.Fill",
        "full.Open": "Lib.cs::Lib.Box.Open",
        "Box": "Lib.cs::Lib.Box",
        "Box`1": "Lib.cs::Lib.Box",
    }


def test_production_code_does_not_call_test_code() -> None:
    result = analyze(
        {
            "src/a.php": "<?php function a() { helper(); }",
            "tests/b.php": "<?php function helper() {} function b() { helper(); }",
        }
    )
    assert result.calls("src/a.php") == {"helper": "unresolved"}
    assert result.calls("tests/b.php") == {"helper": "tests/b.php::helper"}


def test_csharp_tests() -> None:
    result = analyze(
        {
            "test/ATests.cs": """
            class ATests {
                [Fact] public void One() { }
                [NUnit.Framework.TestCase(1)] public void Two(int x) { }
                public void Helper() { }
            }
            """
        }
    )
    assert result.tests("test/ATests.cs") == {"ATests.One", "ATests.Two"}


def test_php() -> None:
    result = analyze(
        {
            "src/Cart.php": r"""<?php
            namespace Shop;

            use Shop\Db\Store;
            use Shop\Db\{Tools as T, Missing};
            use function Shop\Db\fix;
            use Psr\Log\LoggerInterface;

            require_once __DIR__ . '/helpers.php';

            class Cart extends Base implements \Countable
            {
                use Logs;

                private Store $store;

                public function __construct(private ?Store $other, LoggerInterface $logger)
                {
                    parent::__construct();
                    $this->made = new Store();
                }

                public function run(Store $given)
                {
                    $this->store->save();
                    $this->other?->save();
                    $this->made->save();
                    $this->log();
                    self::make()->run();
                    T::go();
                    fix();
                    helper();
                    \Shop\Db\fix();
                    $local = Store::open();
                    $local->save();
                    $f = function ($given) { $given->save(); };
                    strlen('x');
                    $unknown->save();
                }

                public static function make(): static { return new static(); }
            }
            """,
            "src/Base.php": "<?php namespace Shop; class Base { function __construct() {} function log() {} }",
            "src/Logs.php": "<?php namespace Shop; trait Logs { function log() {} }",
            "src/helpers.php": "<?php function helper() {}",
            "src/Db/Store.php": r"""<?php
            namespace Shop\Db;
            class Store { function save() {} static function open(): self { return new self(); } }
            class Tools { static function go() {} }
            function fix() {}
            """,
        }
    )
    store = "src/Db/Store.php::Shop.Db"
    assert result.imports("src/Cart.php") == {
        "Shop\\Db\\Store": f"{store}.Store",
        "Shop\\Db\\Tools": f"{store}.Tools",
        "Shop\\Db\\Missing": "unresolved",
        "Shop\\Db\\fix": f"{store}.fix",
        "Psr\\Log\\LoggerInterface": "external Psr\\Log",
        "helpers.php": "src/helpers.php",
    }
    assert result.bases("src/Cart.php") == {
        "Shop.Cart < Base": "src/Base.php::Shop.Base",
        "Shop.Cart < Countable": "unresolved",
        "Shop.Cart < Logs": "src/Logs.php::Shop.Logs",
    }
    assert result.calls("src/Cart.php") == {
        "parent::__construct": "src/Base.php::Shop.Base.__construct",
        "Store": f"{store}.Store",
        "$this->store->save": f"{store}.Store.save",
        "$this->other?->save": f"{store}.Store.save",
        "$this->made->save": f"{store}.Store.save",
        "$this->log": "src/Logs.php::Shop.Logs.log",
        "": "unresolved",
        "self::make": "src/Cart.php::Shop.Cart.make",
        "T::go": f"{store}.Tools.go",
        "fix": f"{store}.fix",
        "helper": "src/helpers.php::helper",
        "\\Shop\\Db\\fix": f"{store}.fix",
        "Store::open": f"{store}.Store.open",
        "$local->save": f"{store}.Store.save",
        "$given->save": "unresolved",
        "strlen": "unresolved",
        "$unknown->save": "unresolved",
        "Self": "src/Cart.php::Shop.Cart",
    }


def test_php_tests() -> None:
    result = analyze(
        {
            "tests/ATest.php": """<?php
            class ATest extends TestCase {
                function testOne() {}
                /** @test */
                function two() {}
                #[Test] function three() {}
                function helper() {}
            }
            """
        }
    )
    assert result.tests("tests/ATest.php") == {"ATest.testOne", "ATest.two", "ATest.three"}


def _kotlin(body: str, more: str = "") -> dict[str, str | None]:
    source = f"""
class A {{
    val part = C()
    fun f() {{}}
}}
class C {{
    fun go() {{}}
}}
class B {{
    val part = D()
    fun f() {{}}
    fun own() {{}}
{body}
}}
open class D {{
    fun go() {{}}
}}
{more}
"""
    return {
        name: target
        for name, target in analyze({"a.kt": source}).calls("a.kt").items()
        if name in {"f", "own", "this.f", "part.go"}
    }


@pytest.mark.parametrize(
    "block",
    [
        "fun m(a: A) { a.apply { f() } }",
        "fun m(a: A) { a.run { f() } }",
        "fun m(a: A?) { a?.run { f() } }",
        "fun m(a: A) { with(a) { f() } }",
        "fun m() { A().apply { f() } }",
        "fun m(a: A) { a.apply({ f() }) }",
        "fun m(a: A, list: List<Int>) { a.apply { list.forEach { f() } } }",
    ],
)
def test_kotlin_names_in_a_block_belong_to_its_value(block: str) -> None:
    assert _kotlin(block) == {"f": "a.kt::A.f"}


def test_kotlin_block_uses_the_class_for_names_its_value_does_not_have() -> None:
    assert _kotlin("fun m(a: A) { a.apply { own() } }") == {"own": "a.kt::B.own"}


def test_kotlin_block_of_an_unknown_value_is_not_guessed() -> None:
    assert _kotlin("fun m(x: Library) { x.apply { f() } }") == {"f": "unresolved"}
    assert _kotlin("fun m(x: Library) { x.apply { part.go() } }") == {"part.go": "unresolved"}


def test_kotlin_this_and_fields_in_a_block_belong_to_its_value() -> None:
    assert _kotlin("fun m(a: A) { a.apply { this.f() } }") == {"this.f": "a.kt::A.f"}
    assert _kotlin("fun m(a: A) { a.apply { part.go() } }") == {"part.go": "a.kt::C.go"}


@pytest.mark.parametrize("name", ["let", "also", "forEach"])
def test_kotlin_ordinary_blocks_do_not_change_names(name: str) -> None:
    assert _kotlin(f"fun m(a: A) {{ a.{name} {{ f() }} }}") == {"f": "a.kt::B.f"}
    assert _kotlin("fun m() { run { f() } }") == {"f": "a.kt::B.f"}


def test_kotlin_function_that_declares_the_value_of_its_block() -> None:
    more = "fun build(block: A.() -> Unit) {}"
    assert _kotlin("fun m() { build { f() } }", more) == {"f": "a.kt::A.f"}


def test_kotlin_class_inside_a_block_comes_before_its_value() -> None:
    body = """fun m(a: A) {
        a.apply {
            object : D() {
                fun f() {}
                fun k() { f() }
            }
        }
    }"""
    assert _kotlin(body) == {"f": "a.kt::B.m.$1.f"}
