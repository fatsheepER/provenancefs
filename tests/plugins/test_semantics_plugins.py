"""Multi-language AST/symbol semantics plugin unit & Store persistence tests."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from pf_core.plugin_api import (
    BaseSemanticsPlugin,
    PluginRegistry,
    SymbolDelta,
    SymbolSpan,
)
from pf_core.store import Store
from pf_core.view import View
from pf_plugins import build_default_registry
from pf_plugins.semantics import (
    CppSemanticsPlugin,
    PythonSemanticsPlugin,
    RustSemanticsPlugin,
    TypeScriptSemanticsPlugin,
)


def _write_via_view(view: View, relpath: str, payload: bytes) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | 0o644, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def test_python_semantics_ast_decorators_methods_fallback_and_cython() -> None:
    plugin = PythonSemanticsPlugin()
    assert plugin.supports("pkg/wal.py")
    assert plugin.supports("pkg/types.pyi")
    assert plugin.supports("pkg/_fast.pyx")
    assert not plugin.supports("pkg/solver.cpp")

    old_py = """\
import math

def helper(x):
    return x + 1

class WalManager:
    @staticmethod
    def parse_entry(raw):
        return raw.strip()

    async def recover(self, records):
        return sorted(records)

def obsolete():
    return None
"""
    new_py = """\
import math

def helper(x):
    return x + 1

class WalManager:
    @staticmethod
    def parse_entry(raw):
        return raw.strip()

    async def recover(self, records):
        # Fixed deterministic ordering
        return sorted(records, key=lambda r: r[0])

    def compact(self):
        return True

def added_fn():
    return 42
"""
    delta = plugin.extract_delta("pkg/wal.py", old_py, new_py)
    assert delta.language == "python"
    assert set(delta.added) == {"WalManager.compact", "added_fn"}
    assert delta.modified == ("WalManager.recover",)
    # Modifying a method body must NOT falsely mark the enclosing class `WalManager` as modified!
    assert "WalManager" not in delta.modified
    assert delta.removed == ("obsolete",)
    assert "WalManager.parse_entry" in delta.symbol_ranges
    # Decorator `@staticmethod` on line 7 must be included in `parse_entry`'s range.
    assert delta.symbol_ranges["WalManager.parse_entry"][0][0] == 7
    assert delta.changed_lines.startswith("+")

    # Syntax-broken Python gracefully falls back to indentation extractor without raising.
    broken_py = "class Foo:\n    def bar(self):\n        return (\n"
    broken_spans = plugin.extract_symbols("pkg/wip.py", broken_py)
    assert {s.name for s in broken_spans} == {"Foo", "Foo.bar"}

    # Cython `.pyx` extraction (cdef/cpdef functions and cdef class).
    old_pyx = """\
cdef class Matrix:
    cpdef double dot(self, double x):
        return x * 2.0

cdef int fast_sum(int n):
    return n
"""
    new_pyx = """\
cdef class Matrix:
    cpdef double dot(self, double x):
        return x * 3.0

cdef int fast_sum(int n):
    return n

cpdef int new_kernel(int k):
    return k + 1
"""
    pyx_delta = plugin.extract_delta("pkg/_fast.pyx", old_pyx, new_pyx)
    assert pyx_delta.added == ("new_kernel",)
    assert pyx_delta.modified == ("Matrix.dot",)
    assert pyx_delta.removed == ()


def test_cpp_semantics_classes_templates_namespaces_operators_and_comments() -> None:
    plugin = CppSemanticsPlugin()
    assert plugin.supports("src/solver.cpp")
    assert plugin.supports("include/solver.hpp")
    assert plugin.supports("src/kernel.c")
    assert not plugin.supports("src/lib.rs")

    old_cpp = """\
#include <vector>

namespace phys {

// class FakeInComment { void nope() {} };
const char* raw_doc = R"(struct FakeRaw { int ghost() { return 0; } };)";

enum class Mode { Walk, Run };

class Vec3 {
public:
    double x, y, z;

    double norm() const {
        return x * x + y * y + z * z;
    }

    Vec3 operator+(const Vec3& other) const {
        return {x + other.x, y + other.y, z + other.z};
    }
};

template <typename T>
T clamp_val(T v, T lo, T hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

void legacy_step() {
    int a = 1;
}

} // namespace phys
"""
    new_cpp = """\
#include <vector>

namespace phys {

// class FakeInComment { void nope() {} };
const char* raw_doc = R"(struct FakeRaw { int ghost() { return 0; } };)";

enum class Mode { Walk, Run };

class Vec3 {
public:
    double x, y, z;

    double norm() const {
        return x * x + y * y + z * z + 1e-12;
    }

    Vec3 operator+(const Vec3& other) const {
        return {x + other.x, y + other.y, z + other.z};
    }

    double dot(const Vec3& o) const {
        return x * o.x + y * o.y + z * o.z;
    }
};

template <typename T>
T clamp_val(T v, T lo, T hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

extern "C" {
int c_bridge(int n) {
    return n * 2;
}
}

} // namespace phys
"""
    delta = plugin.extract_delta("src/solver.cpp", old_cpp, new_cpp)
    assert delta.language == "cpp"
    assert "FakeInComment" not in delta.symbol_ranges
    assert "FakeRaw" not in delta.symbol_ranges
    assert "phys::Vec3" in delta.symbol_ranges
    assert "phys::Mode" in delta.symbol_ranges
    assert "phys::clamp_val" in delta.symbol_ranges
    assert "phys::Vec3::operator+" in delta.symbol_ranges

    assert set(delta.added) == {"phys::Vec3::dot", "phys::c_bridge"}
    assert delta.modified == ("phys::Vec3::norm",)
    # Editing Vec3::norm must not mark Vec3 itself as modified!
    assert "phys::Vec3" not in delta.modified
    assert delta.removed == ("phys::legacy_step",)

    # Template line is included in `phys::clamp_val`'s start line.
    clamp_start, clamp_end = delta.symbol_ranges["phys::clamp_val"][0]
    assert clamp_start == 27
    assert clamp_end == 30

    # Header prototype declarations in `.hpp`
    old_hpp = "struct Solver {\n    virtual void reset() = 0;\n    double step(double dt);\n};\n"
    new_hpp = "struct Solver {\n    virtual void reset() = 0;\n    double step(double dt, int substeps);\n    void flush();\n};\n"
    hpp_delta = plugin.extract_delta("include/solver.hpp", old_hpp, new_hpp)
    assert hpp_delta.added == ("Solver::flush",)
    assert hpp_delta.modified == ("Solver::step",)


def test_rust_semantics_structs_enums_traits_impls_lifetimes_and_raw_strings() -> None:
    plugin = RustSemanticsPlugin()
    assert plugin.supports("src/archive.rs")
    assert not plugin.supports("src/archive.ts")

    old_rs = """\
/* nested /* fn fake_nested() {} */ comment */
const SAMPLE: &str = r#"fn fake_raw() { struct Nope; }"#;

#[derive(Debug, Clone)]
pub struct Archive<'a> {
    pub data: &'a [u8],
}

pub enum Codec {
    ReedSolomon,
    Xor,
}

pub trait Decoder {
    fn decode(&self, buf: &[u8]) -> usize;
}

impl<'a> Archive<'a> {
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn checksum(&self) -> u32 {
        let ch = '\\'';
        let _ = ch;
        0
    }
}

impl<'a> Decoder for Archive<'a> {
    fn decode(&self, buf: &[u8]) -> usize {
        buf.len()
    }
}

pub fn removed_helper() -> bool {
    false
}
"""
    new_rs = """\
/* nested /* fn fake_nested() {} */ comment */
const SAMPLE: &str = r#"fn fake_raw() { struct Nope; }"#;

#[derive(Debug, Clone)]
pub struct Archive<'a> {
    pub data: &'a [u8],
}

pub enum Codec {
    ReedSolomon,
    Xor,
}

pub trait Decoder {
    fn decode(&self, buf: &[u8]) -> usize;
}

impl<'a> Archive<'a> {
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn checksum(&self) -> u32 {
        let ch = '\\'';
        let _ = ch;
        self.data.iter().map(|b| *b as u32).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

impl<'a> Decoder for Archive<'a> {
    fn decode(&self, buf: &[u8]) -> usize {
        buf.len() + 1
    }
}

pub async fn verify_block(id: u64) -> bool {
    id > 0
}
"""
    delta = plugin.extract_delta("src/archive.rs", old_rs, new_rs)
    assert delta.language == "rust"
    assert "fake_nested" not in delta.symbol_ranges
    assert "fake_raw" not in delta.symbol_ranges
    assert "Nope" not in delta.symbol_ranges

    assert "Archive" in delta.symbol_ranges
    # `#[derive(Debug, Clone)]` on line 4 is included in `Archive`'s start line.
    assert delta.symbol_ranges["Archive"][0][0] == 4
    assert "Codec" in delta.symbol_ranges
    assert "Decoder" in delta.symbol_ranges
    assert "Decoder::decode" in delta.symbol_ranges
    assert "impl Archive" in delta.symbol_ranges
    assert "impl Decoder for Archive" in delta.symbol_ranges

    assert set(delta.added) == {"Archive::is_empty", "verify_block"}
    assert set(delta.modified) == {"Archive::checksum", "<Archive as Decoder>::decode"}
    assert "impl Archive" not in delta.modified
    assert "impl Decoder for Archive" not in delta.modified
    assert delta.removed == ("removed_helper",)


def test_typescript_semantics_classes_methods_arrows_interfaces_and_templates() -> None:
    plugin = TypeScriptSemanticsPlugin()
    assert plugin.supports("src/wal.ts")
    assert plugin.supports("src/App.tsx")
    assert plugin.supports("src/util.mjs")
    assert not plugin.supports("src/util.py")

    old_ts = """\
// function fakeComment() {}
const tmpl = `class FakeTemplate { run() {} }`;

export interface WalEntry {
  lsn: number;
  payload: string;
}

export type EntryId = string | number;

export enum WalState {
  Open,
  Closed,
}

export class WalReader {
  private offset = 0;

  async readNext(): Promise<WalEntry | null> {
    return null;
  }

  reset = () => {
    this.offset = 0;
  };
}

export const formatLsn = (n: number): string => {
  return `lsn:${n}`;
};

function obsoleteHelper() {
  return 0;
}
"""
    new_ts = """\
// function fakeComment() {}
const tmpl = `class FakeTemplate { run() {} }`;

export interface WalEntry {
  lsn: number;
  payload: string;
  crc: number;
}

export type EntryId = string | number;

export enum WalState {
  Open,
  Closed,
}

export class WalReader {
  private offset = 0;

  async readNext(): Promise<WalEntry | null> {
    this.offset += 1;
    return null;
  }

  reset = () => {
    this.offset = 0;
  };

  peek(): number {
    return this.offset;
  }
}

export const formatLsn = (n: number): string => {
  return `lsn:${n}`;
};

export async function validateChecksum(entry: WalEntry): Promise<boolean> {
  return entry.crc >= 0;
}
"""
    delta = plugin.extract_delta("src/wal.ts", old_ts, new_ts)
    assert delta.language == "typescript"
    assert "fakeComment" not in delta.symbol_ranges
    assert "FakeTemplate" not in delta.symbol_ranges
    assert "WalEntry" in delta.symbol_ranges
    assert "EntryId" in delta.symbol_ranges
    assert "WalState" in delta.symbol_ranges
    assert "WalReader" in delta.symbol_ranges
    assert "WalReader.reset" in delta.symbol_ranges
    assert "formatLsn" in delta.symbol_ranges

    assert set(delta.added) == {"WalReader.peek", "validateChecksum"}
    assert set(delta.modified) == {"WalEntry", "WalReader.readNext"}
    assert "WalReader" not in delta.modified
    assert delta.removed == ("obsoleteHelper",)


def test_typescript_semantics_semicolonless_tsx_asi_and_js_jsx() -> None:
    plugin = TypeScriptSemanticsPlugin()

    # Exact regression from TB4-R2-3.2-PF-008: semicolon-less `const FIELDS = [...] as const`
    # immediately preceding `export default function LeadForm()` in TSX.
    old_tsx = """\
import { useState } from 'react'

interface FormState {
  fullName: string
}

export default function LeadForm() {
  const [form, setForm] = useState<FormState>({ fullName: '' })
  return <form>{form.fullName}</form>
}
"""
    new_tsx = """\
import { useState } from 'react'

const TRACKING = {
  source: 'google_ads',
}

const FIELDS = [
  { name: 'fullName', label: 'Full Name' },
] as const

export default function LeadForm() {
  const [form] = useState({ fullName: '' })
  return <form>{FIELDS.map(f => <input key={f.name} value={form.fullName} />)}</form>
}
"""
    delta_tsx = plugin.extract_delta("src/components/LeadForm.tsx", old_tsx, new_tsx)
    assert delta_tsx.language == "typescript"
    assert delta_tsx.removed == ("FormState",)
    assert delta_tsx.modified == ("LeadForm",)
    assert delta_tsx.added == ()
    assert "LeadForm" in delta_tsx.symbol_ranges

    # Semicolon-less TS interface + functions + exported const + namespace + decorators.
    ts_asi = """\
export interface TrackingFields {
  source: string
  campaign: string
}

export const DEFAULT_SOURCE = 'website'

function nonBlankText(v: unknown) {
  return typeof v === 'string' ? v.trim() : ''
}

export namespace Lead.Helpers {
  export function normalize(x: string) {
    return nonBlankText(x)
  }
}

@Sealed
export abstract class BaseHandler {
  abstract handle(): void
  run = () => 1
}
"""
    ts_syms = {s.name: s.kind for s in plugin.extract_symbols("src/lib/tracking.ts", ts_asi)}
    assert ts_syms == {
        "TrackingFields": "interface",
        "DEFAULT_SOURCE": "const",
        "nonBlankText": "function",
        "Lead.Helpers": "namespace",
        "Lead.Helpers.normalize": "function",
        "BaseHandler": "class",
        "BaseHandler.handle": "method",
        "BaseHandler.run": "method",
    }

    # JavaScript / JSX with private arrow class field, generator, and JSX arrow component.
    js_jsx = """\
export class Counter {
  #tick = () => 1
  inc() {
    return this.#tick()
  }
}

export function* ids() {
  yield 1
}

export const Badge = ({ label }) => <span>{label}</span>
"""
    js_syms = {s.name: s.kind for s in plugin.extract_symbols("src/Badge.jsx", js_jsx)}
    assert js_syms == {
        "Counter": "class",
        "Counter.#tick": "method",
        "Counter.inc": "method",
        "ids": "function",
        "Badge": "function",
    }


def test_store_persists_version_semantics_and_handles_empty_and_faulty_plugins(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "app.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (seed / "notes.txt").write_text("hello\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    registry = build_default_registry()
    with Store.initialize(db_path, seed, origin="sem-test", plugins=registry) as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")

        # Edit existing Python file via View -> automatic `version_semantics` row written.
        _write_via_view(view, "app.py", b"def alpha():\n    return 2\n\ndef beta():\n    return 3\n")
        app_versions = store.versions_for_path("app.py")
        assert len(app_versions) == 2
        v2_id = int(app_versions[-1]["id"])
        sem_map = store.get_version_semantics([v2_id])
        assert v2_id in sem_map
        sem = sem_map[v2_id]
        assert sem.language == "python"
        assert sem.added == ("beta",)
        assert sem.modified == ("alpha",)
        assert sem.removed == ()
        assert sem.changed_lines == "+4/-1"
        assert "alpha" in sem.symbol_ranges and "beta" in sem.symbol_ranges

        # Create a brand-new Rust file (0-byte create + write coalesce path in View!) -> still populates semantics!
        _write_via_view(view, "lib.rs", b"pub fn compute(x: i32) -> i32 {\n    x + 1\n}\n")
        rs_vid = int(store.versions_for_path("lib.rs")[-1]["id"])
        rs_sem = store.get_version_semantics([rs_vid])[rs_vid]
        assert rs_sem.language == "rust"
        assert rs_sem.added == ("compute",)
        assert rs_sem.symbol_ranges["compute"] == ((1, 3),)

        # Edit an unsupported `.txt` file -> gracefully records line-count delta with no symbols and no error!
        _write_via_view(view, "notes.txt", b"hello\nworld\n")
        txt_vid = int(store.versions_for_path("notes.txt")[-1]["id"])
        txt_sem = store.get_version_semantics([txt_vid])[txt_vid]
        assert txt_sem.language is None
        assert txt_sem.added == ()
        assert txt_sem.changed_lines == "+1/-0"

        # Deleting a file records removed symbols in tombstone version semantics!
        view.unlink("lib.rs", pid=100)
        tomb_vid = int(store.versions_for_path("lib.rs")[-1]["id"])
        tomb_sem = store.get_version_semantics([tomb_vid])[tomb_vid]
        assert tomb_sem.removed == ("compute",)

    # Empty PluginRegistry (zero plugins): 100% graceful fallback to line-only deltas, zero errors.
    empty_reg = PluginRegistry()
    d_empty = empty_reg.extract_semantics_bytes("app.py", b"def a():\n    pass\n", b"def a():\n    return 1\n")
    assert d_empty == SymbolDelta(language=None, changed_lines="+1/-1")
    d_bin = empty_reg.extract_semantics_bytes("blob.bin", b"\x00\x01", b"\x00\x02")
    assert d_bin.changed_lines == "binary"

    # Fault isolation: crashing custom plugin does not crash registry.
    class _BrokenPlugin(BaseSemanticsPlugin):
        name = "broken"
        extensions = (".py",)

        def extract_symbols(self, path: str, text: str) -> tuple[SymbolSpan, ...]:
            raise RuntimeError("boom inside plugin")

    faulty_reg = PluginRegistry(semantics_plugins=[_BrokenPlugin()])
    d_safe = faulty_reg.extract_semantics_bytes("app.py", b"a = 1\n", b"a = 2\n")
    assert d_safe.changed_lines == "+1/-1"
    assert d_safe.language is None
