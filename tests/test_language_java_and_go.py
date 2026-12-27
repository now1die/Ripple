"""Java and Go analysis."""

from __future__ import annotations

import pytest

from tests.language_helpers import analyze


def test_java_declarations_and_calls() -> None:
    result = analyze(
        {
            "src/main/java/shop/Cart.java": """
            package shop;
            import shop.db.Store;
            import java.util.List;
            import static shop.db.Tools.fix;
            public class Cart extends Base implements Runnable {
              private final Store store = new Store();
              Cart(int size) { super(size); }
              public void run() {
                store.save(1); this.store.save(1, 2); store.save(1, 2, 3);
                log("x"); own(); fix(); shop.db.Tools.fix(); Helper.help();
                var made = Store.open(); made.close();
                List<String> list = null; list.add("x");
                items.forEach(item -> item.run());
              }
              void own() {}
            }
            """,
            "src/main/java/shop/Base.java": "package shop; class Base { void log(String s) {} }",
            "src/main/java/shop/Helper.java": "package shop; interface Helper { static void help() {} }",
            "src/main/java/shop/db/Store.java": """
            package shop.db;
            public class Store {
              public void save(int a) {}
              public void save(int a, int b) {}
              public void close() {}
              public static Store open() { return null; }
            }
            """,
            "src/main/java/shop/db/Tools.java": "package shop.db; enum Tools { A; static void fix() {} }",
        }
    )
    cart = "src/main/java/shop/Cart.java"
    store = "src/main/java/shop/db/Store.java::Store"
    tools = "src/main/java/shop/db/Tools.java::Tools"
    assert result.imports(cart) == {
        "shop.db.Store": store,
        "java.util.List": "external java.util",
        "shop.db.Tools.fix": f"{tools}.fix",
    }
    assert result.bases(cart) == {
        "Cart < Base": "src/main/java/shop/Base.java::Base",
        "Cart < Runnable": "unresolved",
    }
    calls = [
        (item.attributes["call_expression"], result.label(item.target_entity_id))
        for item in result.relationships(cart, "CALLS")
    ]
    assert dict(calls) == {
        "new Store()": store,
        "store.save(1)": f"{store}.save",
        "this.store.save(1, 2)": f"{store}.save",
        "store.save(1, 2, 3)": None,
        'log("x")': "src/main/java/shop/Base.java::Base.log",
        "own()": f"{cart}::Cart.own",
        "fix()": f"{tools}.fix",
        "shop.db.Tools.fix()": f"{tools}.fix",
        "Helper.help()": "src/main/java/shop/Helper.java::Helper.help",
        "Store.open()": f"{store}.open",
        "made.close()": f"{store}.close",
        'list.add("x")': None,
        "items.forEach(item -> item.run())": None,
        "item.run()": None,
    }


def test_java_overloads_with_the_same_length_are_ambiguous() -> None:
    result = analyze(
        {"A.java": "class A { void f(int a) {} void f(String a) {} void g() { f(1); } }"}
    )
    assert result.calls("A.java") == {"f": "ambiguous"}


@pytest.mark.parametrize(
    "body",
    [
        "class A extends Unknown { void g() { f(); } }",
        "class A { void g(B f) { f.f(); } }",
        "class A { void g() { new Unknown() { void h() { f(); } }; } void f() {} }",
    ],
)
def test_java_calls_that_could_be_elsewhere_are_not_linked(body: str) -> None:
    result = analyze({"A.java": body, "F.java": "class F { static void f() {} }"})
    assert result.calls("A.java").get("f", "unresolved") == "unresolved"
    assert result.calls("A.java").get("f.f", "unresolved") == "unresolved"


def test_java_prefers_the_same_source_folder() -> None:
    files = {}
    for copy in ("before", "after"):
        files[f"{copy}/src/main/java/a/A.java"] = "package a; class A { void f() { new B(); } }"
        files[f"{copy}/src/main/java/a/B.java"] = "package a; class B {}"
        files[f"{copy}/src/test/java/a/ATest.java"] = (
            "package a; class ATest { @Test void works() { new B(); } }"
        )
    result = analyze(files)
    for copy in ("before", "after"):
        expected = {"B": f"{copy}/src/main/java/a/B.java::B"}
        assert result.calls(f"{copy}/src/main/java/a/A.java") == expected
        assert result.calls(f"{copy}/src/test/java/a/ATest.java") == expected
        assert result.tests(f"{copy}/src/test/java/a/ATest.java") == {"ATest.works"}


def test_go_packages_methods_and_embedding() -> None:
    result = analyze(
        {
            "go.mod": "module example.com/shop\n",
            "main.go": """
            package main

            import (
                "fmt"
                db "example.com/shop/internal/store"
                "github.com/x/y/v2"
            )

            type App struct {
                Logger
                store *db.Store
            }

            func (a *App) Run() {
                a.store.Save(1)
                a.Log("x")
                a.Logger.Log("x")
                helper()
                fmt.Println()
                y.Do()
            }

            func main() {
                app := &App{}
                app.Run()
                s, err := db.Open()
                s.Save(1)
                err.Error()
                db.hidden()
                func(helper int) { helper() }(1)
            }
            """,
            "helper.go": """
            package main

            type Logger interface { Log(text string) }

            func helper() {}
            """,
            "internal/store/store.go": """
            package store

            type Store struct{}

            func Open() (*Store, error) { return nil, nil }
            func hidden() {}
            """,
            "internal/store/save.go": "package store\n\nfunc (s *Store) Save(id int) {}\n",
        }
    )
    assert result.calls("main.go") == {
        "a.store.Save": "internal/store/save.go::Store.Save",
        "a.Log": "helper.go::Logger.Log",
        "a.Logger.Log": "helper.go::Logger.Log",
        "helper": "unresolved",  # The last one is the parameter.
        "fmt.Println": "unresolved",
        "y.Do": "unresolved",
        "app.Run": "main.go::App.Run",
        "db.Open": "internal/store/store.go::Open",
        "s.Save": "internal/store/save.go::Store.Save",
        "err.Error": "unresolved",
        "db.hidden": "unresolved",
        "": "unresolved",
    }
    helpers = [
        result.label(item.target_entity_id)
        for item in result.relationships("main.go", "CALLS")
        if item.attributes["callable_name"] == "helper"
    ]
    assert helpers == ["helper.go::helper", None]
    imports = {
        (item.attributes["imported_module"], result.label(item.target_entity_id))
        for item in result.relationships("main.go", "IMPORTS")
    }
    assert imports == {
        ("fmt", None),
        ("github.com/x/y/v2", None),
        ("example.com/shop/internal/store", "internal/store/store.go"),
        ("example.com/shop/internal/store", "internal/store/save.go"),
    }


def test_go_tests() -> None:
    result = analyze(
        {
            "go.mod": "module m",
            "a.go": "package a\n\nfunc Add() {}\n",
            "a_test.go": "package a\n\nfunc TestAdd(t *testing.T) { Add() }\nfunc Testing() {}\n",
            "b_test.go": 'package a_test\n\nimport "m"\n\nfunc TestB(t *testing.T) { a.Add() }\n',
        }
    )
    assert result.tests("a_test.go") == {"TestAdd"}
    assert result.calls("a_test.go") == {"Add": "a.go::Add"}
    assert result.calls("b_test.go") == {"a.Add": "a.go::Add"}


def test_go_builds_for_different_systems_are_ambiguous() -> None:
    result = analyze(
        {
            "a_linux.go": "package a\n\nfunc f() {}\n",
            "a_windows.go": "package a\n\nfunc f() {}\n",
            "b.go": "package a\n\nfunc g() { f() }\n",
        }
    )
    assert result.calls("b.go") == {"f": "ambiguous"}
