"""C and C++ analysis."""

from __future__ import annotations

import pytest

from ingestion.pipeline import detect_header_languages
from tests.language_helpers import analyze


def test_c_functions_need_a_visible_declaration() -> None:
    result = analyze(
        {
            "src/main.c": """
            #include <stdio.h>
            #include "list.h"

            static int helper(int a) { return a; }

            int main(void)
            {
                node_t *node = make(1);
                add(node, 2);
                add(node);
                node->next->ops->run(1);
                helper(1);
                hidden();
                secret();
                SQUARE(2);
                printf("x");
                int (*callback)(int) = helper;
                callback(1);
                return 0;
            }
            """,
            "src/list.h": """
            #ifndef LIST_H
            #define LIST_H
            #define SQUARE(x) ((x) * (x))
            typedef struct node { int value; struct node *next; struct ops *ops; } node_t;
            node_t *make(int value);
            int add(node_t *node, int value);
            #endif
            """,
            "src/list.c": """
            #include "list.h"
            node_t *make(int value) { return 0; }
            int add(node_t *node, int value) { return helper(value); }
            static int helper(int a) { return a; }
            int hidden(void) { return 1; }
            static int secret(void) { return 1; }
            """,
            "other/list.c": "int add(int a, int b) { return a + b; }",
        }
    )
    assert result.imports("src/main.c") == {
        "stdio.h": "external stdio.h",
        "list.h": "src/list.h",
    }
    assert result.kinds("src/list.h") == {
        "SQUARE": "function macro",
        "node": "class struct",
        "node_t": "class type",
    }
    calls = {
        item.attributes["call_expression"]: result.label(item.target_entity_id)
        for item in result.relationships("src/main.c", "CALLS")
    }
    assert calls == {
        "make(1)": "src/list.c::make",
        "add(node, 2)": "src/list.c::add",
        "add(node)": None,
        "node->next->ops->run(1)": None,
        "helper(1)": "src/main.c::helper",
        "hidden()": None,
        "secret()": None,
        "SQUARE(2)": "src/list.h::SQUARE",
        'printf("x")': None,
        "callback(1)": None,
    }
    assert result.calls("src/list.c") == {"helper": "src/list.c::helper"}


def test_c_functions_with_two_definitions_are_ambiguous() -> None:
    result = analyze(
        {
            "io.h": "void flush(void);",
            "io_linux.c": '#include "io.h"\nvoid flush(void) {}',
            "io_windows.c": '#include "io.h"\nvoid flush(void) {}',
            "main.c": '#include "io.h"\nint main(void) { flush(); }',
        }
    )
    assert result.calls("main.c") == {"flush": "ambiguous"}


def test_cpp() -> None:
    result = analyze(
        {
            "include/shop/cart.hpp": """
            #pragma once
            #include <memory>
            #include "shop/store.hpp"

            namespace shop {
            class Cart : public Base<int>, private db::Lock {
             public:
              explicit Cart(int size);
              void run(int times, bool now = true);
              virtual void pure() = 0;
              static Cart* make();
              void inlined() { run(1); pure(); }
             private:
              std::unique_ptr<db::Store> store_;
              db::Store plain_;
            };
            }
            """,
            "include/shop/store.hpp": """
            namespace shop {
            template <typename T> class Base { public: void log(T value) {} };
            template <> class Base<char> { public: void log(char value) {} };
            namespace db {
            struct Lock { void lock() {} };
            class Store { public: void save(int id); void save(int id, int more) {} };
            void open(int mode);
            }
            }
            """,
            "src/store.cpp": """
            #include <shop/store.hpp>
            namespace shop::db {
            void Store::save(int id) {}
            void open(int mode) {}
            }
            """,
            "src/cart.cpp": """
            #include "shop/cart.hpp"
            using namespace shop;
            namespace data = shop::db;
            using shop::db::open;

            shop::Cart::Cart(int size) {}
            Cart* Cart::make() { return nullptr; }

            void Cart::run(int times, bool now)
            {
                store_->save(1);
                this->plain_.save(1, 2);
                lock();
                log(1);
                data::open(1);
                open(2);
                ::shop::db::open(3);
                auto made = Cart::make();
                made->inlined();
                db::Store local(1);
                local.save(1);
                auto unique = std::make_unique<db::Store>();
                unique->save(1);
                auto created = new Cart(1);
                created->run(1);
                std::move(made);
                auto function = [](db::Store made) { made.save(1); };
                function(1);
                static_cast<Cart*>(created)->run(1);
            }
            """,
            "tests/cart_test.cpp": """
            #include "shop/cart.hpp"
            class CartTest : public testing::Test { protected: void prepare() {} };
            TEST(Simple, Works) { shop::Cart::make(); }
            TEST_F(CartTest, Prepared) { prepare(); }
            TEST_CASE("a name", "[tag]") { shop::Cart::make(); }
            """,
            "other/unrelated.cpp": "class Cart { void run(int a) {} };",
        }
    )
    header, source = "include/shop/cart.hpp", "src/cart.cpp"
    store = "include/shop/store.hpp"
    assert result.imports(source) == {"shop/cart.hpp": header}
    assert result.bases(header) == {
        "shop.Cart < Base": f"{store}::shop.Base",
        "shop.Cart < db.Lock": f"{store}::shop.db.Lock",
    }
    assert result.calls(header) == {
        "run": f"{source}::Cart.run",
        "pure": f"{header}::shop.Cart.pure",
    }
    calls = {
        item.attributes["call_expression"]: result.label(item.target_entity_id)
        for item in result.relationships(source, "CALLS")
    }
    save = "src/store.cpp::shop.db.Store.save"
    opened = "src/store.cpp::shop.db.open"
    assert calls == {
        "store_->save(1)": save,
        "this->plain_.save(1, 2)": f"{store}::shop.db.Store.save",
        "lock()": f"{store}::shop.db.Lock.lock",
        "log(1)": f"{store}::shop.Base.log",
        "data::open(1)": opened,
        "open(2)": opened,
        "::shop::db::open(3)": opened,
        "Cart::make()": f"{source}::Cart.make",
        "made->inlined()": f"{header}::shop.Cart.inlined",
        "local(1)": f"{store}::shop.db.Store",
        "local.save(1)": save,
        "std::make_unique<db::Store>()": None,
        "unique->save(1)": save,
        "new Cart(1)": f"{header}::shop.Cart",
        "created->run(1)": f"{source}::Cart.run",
        "std::move(made)": None,
        "made.save(1)": save,
        "function(1)": None,
        "static_cast<Cart*>(created)->run(1)": None,
    }
    tests = "tests/cart_test.cpp"
    assert result.tests(tests) == {"Simple.Works", "CartTest.Prepared", "a name"}
    assert result.calls(tests) == {
        "shop::Cart::make": f"{source}::Cart.make",
        "prepare": f"{tests}::CartTest.prepare",
    }


def test_macros_do_not_hide_code() -> None:
    api = """
    #ifndef API_H
    #define API_H
    #if LIB_HAS(<version>) && \\
        LIB_HAS(<bit>)
    #  include "other.h"
    #endif
    #define LIB_BEGIN_NAMESPACE \\
      namespace lib {           \\
      inline namespace v2 {
    #define LIB_END_NAMESPACE \\
      }                       \\
      }
    LIB_BEGIN_NAMESPACE
    LIB_API(const char *) name(int id);
    LIB_API int size(int id);
    struct Item { void *(LIB_CALL *make)(int size); void run() {} };
    LIB_END_NAMESPACE
    #endif
    """
    source = """
    #include "api.h"
    LIB_BEGIN_NAMESPACE
    LIB_API(const char *) name(int id) { return size(id); }
    LIB_API int size(int id) { return id; }
    LIB_END_NAMESPACE
    int main() { lib::size(1); lib::Item item; item.run(); }
    """
    result = analyze({"api.h": api, "api.cpp": source})
    assert not result.results["api.cpp"].parse_status.has_error
    assert not result.results["api.h"].parse_status.has_error
    assert result.calls("api.cpp") == {
        "size": "api.cpp::size",
        "lib::size": "api.cpp::size",
        "item.run": "api.h::Item.run",
    }
    [name] = [item for item in result.results["api.cpp"].entities if item.name == "name"]
    assert name.source_range.startswith(b"LIB_API(const char *) name") or (
        name.source_range.startswith(b"const char *) name")
    )


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"a.h": "int f(void);", "a.c": '#include "a.h"'}, "c"),
        ({"a.h": "int f();", "a.cpp": '#include "a.h"'}, "cpp"),
        ({"a.h": "int f();", "b.h": '#include "a.h"', "a.cc": '#include "x/b.h"'}, "cpp"),
        ({"x/a.h": "int f();", "x/b.h": '#include "a.h"', "a.cc": '#include "x/b.h"'}, "cpp"),
        ({"a.h": "int f();", "a.c": '#include "a.h"', "b.cpp": '#include "a.h"'}, "c"),
        ({"a.h": "class A {};", "a.c": '#include "a.h"', "b.cpp": '#include "a.h"'}, "cpp"),
        ({"a.h": "namespace a {}"}, "cpp"),
        ({"a.h": "int f();"}, None),
        ({"a.h": "@interface A", "a.c": '#include "a.h"'}, None),
    ],
)
def test_language_of_headers(files: dict[str, str], expected: str | None) -> None:
    contents = {path: source.encode() for path, source in files.items()}
    decided = {path: item.language for path, item in detect_header_languages(contents).items()}
    name = "x/a.h" if "x/a.h" in files else "a.h"
    assert decided.get(name) == expected


def test_readable_parts_of_a_broken_file_are_kept() -> None:
    broken = "int first(void) { return 1; }\nint ((( {\n#define TWICE(x) ((x) * 2)\n"
    result = analyze({"a.c": broken + "int second(void) { return first(); }\n"})
    assert result.results["a.c"].parse_status.has_error
    assert {"first", "second"} <= set(result.kinds("a.c"))
    assert result.calls("a.c") == {"first": "a.c::first"}
