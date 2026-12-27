"""Rust, Swift and Ruby analysis."""

from __future__ import annotations

from tests.language_helpers import analyze


def test_rust() -> None:
    result = analyze(
        {
            "Cargo.toml": '[workspace]\nmembers = ["crates/*"]\n',
            "crates/store/Cargo.toml": '[package]\nname = "my-store"\n',
            "crates/store/src/lib.rs": """
            mod disk;
            pub mod tools;
            pub use disk::Store;
            macro_rules! make { () => {} }
            """,
            "crates/store/src/disk.rs": """
            use crate::tools::*;

            pub trait Save { fn save(&self); fn twice(&self) { self.save(); } }
            pub struct Store { inner: Box<Inner> }
            struct Inner;
            impl Store {
                pub fn open() -> Result<Self, String> { Ok(Store { inner: Box::new(Inner) }) }
                pub fn go(&self) { self.inner.run(); self.twice(); fix(); Self::open(); make!(); }
            }
            impl Inner { fn run(&self) {} }
            impl Save for Store { fn save(&self) {} }
            """,
            "crates/store/src/tools.rs": """
            use super::Store;
            pub fn fix() {}
            impl Store { pub fn extra(&self) { super::tools::fix(); } }
            impl std::fmt::Display for Store {}
            """,
            "crates/app/Cargo.toml": '[package]\nname = "app"\n[[bin]]\npath = "main.rs"\n',
            "crates/app/main.rs": """
            use my_store::{tools, Store as S, tools::fix as repair};
            use std::io;
            use my_store::disk::Save;

            fn main() {
                let store = S::open().unwrap();
                store.go();
                store.extra();
                store.save();
                tools::fix();
                repair();
                println!("{}", inner::help(store.go()));
                items.iter().map(|store| store.go());
                io::stdin();
            }

            fn generic<T: Save>(value: &T) { value.save(); }

            mod inner { pub fn help() { super::main(); } }

            #[cfg(test)]
            mod tests {
                use super::*;
                #[test]
                fn works() { assert_eq!(generic(1), inner::help()); }
            }
            """,
        }
    )
    main, disk = "crates/app/main.rs", "crates/store/src/disk.rs"
    lib, tools = "crates/store/src/lib.rs", "crates/store/src/tools.rs"
    assert result.imports(lib) == {
        "disk": disk,
        "tools": tools,
        "disk::Store": f"{disk}::Store",
    }
    assert result.imports(main) == {
        "my_store::tools": tools,
        "my_store::Store": f"{disk}::Store",
        "my_store::tools::fix": f"{tools}::fix",
        "std::io": "external std",
        "my_store::disk::Save": f"{disk}::Save",
        "super:*": main,
    }
    assert result.bases(disk) == {"Store < Save": f"{disk}::Save"}
    assert result.calls(disk) == {
        "self.save": f"{disk}::Save.save",
        "Store": f"{disk}::Store",
        "Ok": "unresolved",
        "Box::new": "unresolved",
        "self.inner.run": f"{disk}::Inner.run",
        "self.twice": f"{disk}::Save.twice",
        "fix": f"{tools}::fix",
        "Self::open": f"{disk}::Store.open",
        "make!": f"{lib}::make!",
    }
    assert result.calls(tools) == {"super::tools::fix": f"{tools}::fix"}
    calls = {
        (result.label(item.source_entity_id), item.attributes["callable_name"]): result.label(
            item.target_entity_id
        )
        for item in result.relationships(main, "CALLS")
    }
    assert calls == {
        (f"{main}::main", "S::open"): f"{disk}::Store.open",
        (f"{main}::main", ""): None,
        (f"{main}::main", "store.go"): None,  # The last one is the closure's parameter.
        (f"{main}::main", "store.extra"): f"{tools}::Store.extra",
        (f"{main}::main", "store.save"): f"{disk}::Store.save",
        (f"{main}::main", "tools::fix"): f"{tools}::fix",
        (f"{main}::main", "repair"): f"{tools}::fix",
        (f"{main}::main", "inner.help"): f"{main}::inner.help",
        (f"{main}::main", "items.iter"): None,
        (f"{main}::main", "io::stdin"): None,
        (f"{main}::generic", "value.save"): f"{disk}::Save.save",
        (f"{main}::inner.help", "super::main"): f"{main}::main",
        (f"{main}::tests.works", "generic"): f"{main}::generic",
        (f"{main}::tests.works", "inner.help"): f"{main}::inner.help",
    }
    assert result.tests(main) == {"tests.works"}


def test_rust_type_in_another_file_gets_the_trait() -> None:
    result = analyze(
        {
            "Cargo.toml": '[package]\nname = "a"\n',
            "src/lib.rs": "mod a; mod b;",
            "src/a.rs": "pub struct A;",
            "src/b.rs": "use crate::a::A; trait T { fn t(&self) {} } impl T for A {} fn f(a: A) { a.t(); }",
        }
    )
    [item] = result.relationships("src/b.rs", "INHERITS")
    assert result.label(item.source_entity_id) == "src/a.rs::A"
    assert result.label(item.target_entity_id) == "src/b.rs::T"
    assert result.calls("src/b.rs") == {"a.t": "src/b.rs::T.t"}


def test_swift() -> None:
    main, store = "Sources/App/Main.swift", "Sources/App/Store.swift"
    result = analyze(
        {
            "Package.swift": """
            let package = Package(name: "App", targets: [
                .target(name: "App"),
                .testTarget(name: "AppTests", dependencies: ["App"]),
            ])
            """,
            main: """
            import Foundation

            class Cart: Base, Saving {
                private let store: Store
                var other: Store?

                init(store: Store) { self.store = store; super.init(size: 1) }

                func run(_ given: Store) {
                    store.save(1)
                    self.other?.save(1, now: true)
                    store.save(later: 1)
                    given.close()
                    log("x")
                    extra()
                    let made = Store.make()
                    made.close()
                    Store()
                    print("x")
                    items.forEach { store in store.close() }
                    items.forEach { $0.close() }
                    given.each { _ in }
                }
            }
            """,
            store: """
            struct Store {
                func save(_ id: Int, now: Bool = false) {}
                func close() {}
                static func make() -> Store { Store() }
                func each(action: (Int) -> Void) {}
            }

            class Base {
                init(size: Int) {}
                func log(_ text: String) {}
            }

            protocol Saving {}
            protocol Sized {}
            extension Store: Sized {}
            """,
            "Sources/App/Cart+Extra.swift": "extension Cart: Sized { func extra() { run(store) } }",
            "Tests/AppTests/CartTests.swift": """
            import XCTest
            @testable import App

            final class CartTests: XCTestCase {
                func testRun() { Store().close(); Store.make() }
                func helper() {}
            }
            """,
        }
    )
    assert result.bases(main) == {
        "Cart < Base": f"{store}::Base",
        "Cart < Saving": f"{store}::Saving",
    }
    assert result.bases(store) == {"Store < Sized": f"{store}::Sized"}
    [item] = result.relationships("Sources/App/Cart+Extra.swift", "INHERITS")
    assert result.label(item.source_entity_id) == f"{main}::Cart"
    calls = {
        item.attributes["call_expression"]: result.label(item.target_entity_id)
        for item in result.relationships(main, "CALLS")
    }
    assert calls == {
        "super.init(size: 1)": f"{store}::Base.init",
        "store.save(1)": f"{store}::Store.save",
        "self.other?.save(1, now: true)": f"{store}::Store.save",
        "store.save(later: 1)": None,
        "given.close()": f"{store}::Store.close",
        'log("x")': f"{store}::Base.log",
        "extra()": "Sources/App/Cart+Extra.swift::Cart.extra",
        "Store.make()": f"{store}::Store.make",
        "made.close()": f"{store}::Store.close",
        "Store()": f"{store}::Store",
        'print("x")': None,
        "items.forEach { store in store.close() }": None,
        "store.close()": None,
        "items.forEach { $0.close() }": None,
        "$0.close()": None,
        "given.each { _ in }": f"{store}::Store.each",
    }
    assert result.calls("Sources/App/Cart+Extra.swift") == {"run": f"{main}::Cart.run"}
    tests = "Tests/AppTests/CartTests.swift"
    assert result.tests(tests) == {"CartTests.testRun"}
    assert result.calls(tests)["Store.make"] == f"{store}::Store.make"


def test_ruby() -> None:
    cart, store = "lib/shop/cart.rb", "lib/shop/store.rb"
    result = analyze(
        {
            cart: """
            require 'json'
            require 'shop/store'
            require_relative 'logs'

            module Shop
              class Cart < Base
                include Logs

                def initialize(size)
                  @store = Store.new
                  super(size)
                end

                def run(given)
                  @store.save(1)
                  log 'x'
                  self.own
                  own
                  given
                  Store.open
                  local = Shop::Store.new
                  local.save(2)
                  items.each { |local| local.save }
                  self.class.make
                  given.save
                  helper(1)
                end

                def own; end
                def given; end
                def self.make; new(1); end
                def make; end
              end
            end
            """,
            store: """
            module Shop
              class Base
                def initialize(size); end
              end
              class Store
                def save(id); end
                class << self
                  def open; end
                end
              end
            end
            def helper(x) = x
            """,
            "lib/shop/logs.rb": "module Shop::Logs\n  def log(text); end\nend\n",
        }
    )
    assert result.imports(cart) == {
        "json": "external json",
        "shop/store": store,
        "logs": "lib/shop/logs.rb",
    }
    assert result.bases(cart) == {
        "Shop.Cart < Base": f"{store}::Shop.Base",
        "Shop.Cart < Logs": "lib/shop/logs.rb::Shop.Logs",
    }
    calls = {
        item.attributes["call_expression"]: result.label(item.target_entity_id)
        for item in result.relationships(cart, "CALLS")
    }
    assert calls == {
        "Store.new": f"{store}::Shop.Store",
        "super(size)": f"{store}::Shop.Base.initialize",
        "@store.save(1)": f"{store}::Shop.Store.save",
        "log 'x'": "lib/shop/logs.rb::Shop.Logs.log",
        "self.own": f"{cart}::Shop.Cart.own",
        "own": f"{cart}::Shop.Cart.own",
        "Store.open": f"{store}::Shop.Store.open",
        "Shop::Store.new": f"{store}::Shop.Store",
        "local.save(2)": f"{store}::Shop.Store.save",
        "items.each { |local| local.save }": None,
        "local.save": None,
        "self.class.make": f"{cart}::Shop.Cart.make",
        "given.save": None,
        "helper(1)": f"{store}::helper",
        "new(1)": None,
    }


def test_ruby_tests() -> None:
    result = analyze(
        {
            "test/a_test.rb": """
            class ATest < Minitest::Test
              def test_one; end
              def helper; end
              test 'two' do
                helper
              end
            end
            """,
            "spec/a_spec.rb": """
            RSpec.describe A do
              context 'when x' do
                it 'works' do
                  go
                end
              end
            end
            """,
        }
    )
    assert result.tests("test/a_test.rb") == {"ATest.test_one", "ATest.two"}
    assert result.calls("test/a_test.rb") == {"helper": "test/a_test.rb::ATest.helper"}
    assert result.tests("spec/a_spec.rb") == {"A.when x.works"}
