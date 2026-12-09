//! Build-time WGSL compilation, shared by the `build.rs` of every crate of
//! the camera stack that carries kernels (`gpu`, `isp`), so that they all
//! compile and check kernels by the same rules.
//!
//! - [`assemble`]: a kernel's source is its file plus the shared modules it
//!   names with `//#use <path>` lines, each module included once, before the
//!   file that uses it. WGSL has no `#include`; this is the build's.
//! - [`expand`]: `{{NAME}}` in the assembled text takes a define's value
//!   (the entry point's name). A crate makes its build-time variants by
//!   writing typed constants ahead of the source, which the kernels branch
//!   on and the driver folds: no text is kept or dropped by a switch, and
//!   no pipeline override is used, so each variant is its own SPIR-V module
//!   over the same source.
//! - [`compile`]: naga parses the WGSL and validates it with every
//!   validation flag (push constants allowed, subgroup operations when the
//!   kernel asks for them), then writes SPIR-V 1.3. An index into an array
//!   of workgroup or function memory, a vector or a matrix is checked by
//!   naga (policy Restrict: an out-of-range index is clamped to the last
//!   element), since nothing else guards that memory. An index into a
//!   storage buffer is not: the device the kernels run on is opened with
//!   Vulkan's robust buffer access (hyprnux-camera-stack-gpu refuses a
//!   device without it), so an out-of-range load returns a value from the
//!   buffer or zero and an out-of-range store changes nothing outside the
//!   buffer. Either way no kernel reads or writes outside its buffers, and
//!   the buffer accesses carry no clamp of their own (each one cost a buffer
//!   length lookup and a select). A kernel has exactly one compute entry
//!   point, with the kernel's name, and a constant workgroup size.
//! - [`write_table`]: the words go to `OUT_DIR/<name>.spv`, and
//!   `OUT_DIR/kernels.rs` lists them with each entry point's workgroup size.
//!
//! One rewrite follows naga's output: naga 27 decorates every array type with
//! `ArrayStride`, including the arrays of `var<workgroup>` variables, and
//! Vulkan forbids explicit layout on Workgroup storage
//! (VUID-StandaloneSpirv-None-10684, enforced by spirv-val). The rewrite
//! drops that decoration from arrays reachable only through Workgroup
//! pointers, and fails when such an array is also used by a storage class
//! that needs the stride.
//!
//! A second rewrite concerns atomics. WGSL atomics are relaxed, and naga 27
//! writes them with Relaxed order plus the storage-class bit of the memory
//! they touch (WorkgroupMemory, UniformMemory). A storage-class bit only
//! means something together with an order, and Vulkan now forbids it on a
//! relaxed operation (VUID-StandaloneSpirv-MemorySemantics-10871, enforced
//! by spirv-val). The rewrite points each such operand at a constant
//! without those bits: the same relaxed operation, as the WGSL wrote it.
//! Ordering between invocations stays with the barriers, whose semantics
//! carry AcquireRelease and are kept. [`spirv_val`] lets the crates' tests
//! run the validator on the result.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use naga::back::spv;
use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};
use naga::valid::{Capabilities, ValidationFlags, Validator};

/// The `.wgsl` files directly inside `dir`, sorted by name.
pub fn wgsl_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let shown = dir.display();
    let entries =
        std::fs::read_dir(dir).map_err(|error| format!("cannot list {shown}: {error}"))?;
    let mut files = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|error| format!("cannot list {shown}: {error}"))?
            .path();
        if path.is_file() && path.extension().is_some_and(|e| e == "wgsl") {
            files.push(path);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("no kernel in {shown}"));
    }
    Ok(files)
}

/// A kernel or entry point name, which also becomes a Rust constant:
/// lower-case ASCII letters, digits and underscores, starting with a letter.
pub fn check_name(name: &str) -> Result<(), String> {
    let valid = name.starts_with(|first: char| first.is_ascii_lowercase())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    if valid {
        Ok(())
    } else {
        Err(format!(
            "{name:?}: a kernel name is lower-case ASCII, digits and underscores"
        ))
    }
}

/// The file stem of `path`, checked by [`check_name`].
pub fn kernel_name(path: &Path) -> Result<String, String> {
    let name = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .ok_or_else(|| format!("{}: the file name is not UTF-8", path.display()))?;
    check_name(name).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(name.to_string())
}

/// An assembled source and every file it was made from (for
/// `cargo:rerun-if-changed`).
#[derive(Debug, Clone)]
pub struct Assembled {
    pub source: String,
    pub files: Vec<PathBuf>,
}

const USE_DIRECTIVE: &str = "//#use ";

/// `entry` with every module it names by `//#use <path>` (relative to
/// `root`), recursively, each included once and before its first user.
pub fn assemble(root: &Path, entry: &Path) -> Result<Assembled, String> {
    let mut out = Assembled {
        source: String::new(),
        files: Vec::new(),
    };
    let mut open = Vec::new();
    include(root, entry, &mut out, &mut open)?;
    Ok(out)
}

fn include(
    root: &Path,
    path: &Path,
    out: &mut Assembled,
    open: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if out.files.iter().any(|done| done == path) {
        return Ok(());
    }
    if open.iter().any(|busy| busy == path) {
        return Err(format!("{}: the module uses itself", path.display()));
    }
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    open.push(path.to_path_buf());
    let mut body = String::new();
    for line in text.lines() {
        match line.trim().strip_prefix(USE_DIRECTIVE) {
            Some(module) => include(root, &root.join(module.trim()), out, open)?,
            None => {
                body.push_str(line);
                body.push('\n');
            }
        }
    }
    open.pop();
    let relative = path.strip_prefix(root).unwrap_or(path);
    let _ = writeln!(out.source, "// ---- {} ----", relative.display());
    out.source.push_str(&body);
    out.files.push(path.to_path_buf());
    Ok(())
}

/// `source` with every `{{NAME}}` replaced by its define. An unknown name,
/// an unclosed placeholder or a `//#` directive (the build has none but
/// `//#use`, which [`assemble`] resolves) is an error; a define the source
/// does not use is not.
pub fn expand(source: &str, shown: &str, defines: &[(&str, String)]) -> Result<String, String> {
    let mut out = String::with_capacity(source.len());
    for (number, line) in (1..).zip(source.lines()) {
        let at = |message: String| format!("{shown}:{number}: {message}");
        let trimmed = line.trim();
        if trimmed.starts_with("//#") {
            return Err(at(format!("unknown directive {trimmed:?}")));
        }
        let mut rest = line;
        while let Some(start) = rest.find("{{") {
            out.push_str(&rest[..start]);
            let after = &rest[start + 2..];
            let end = after
                .find("}}")
                .ok_or_else(|| at("an unclosed {{ placeholder".to_string()))?;
            let name = &after[..end];
            let value = defines
                .iter()
                .find(|(define, _)| *define == name)
                .map(|(_, value)| value)
                .ok_or_else(|| at(format!("unknown define {name:?}")))?;
            out.push_str(value);
            rest = &after[end + 2..];
        }
        out.push_str(rest);
        out.push('\n');
    }
    Ok(out)
}

/// How a kernel is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// The kernel uses subgroup operations: naga's subgroup capability is
    /// enabled (every operation, compute stage). The WGSL needs no
    /// `enable subgroups;`, which naga 27 rejects.
    pub subgroups: bool,
    /// naga zero-fills every `var<workgroup>` at the entry point, as WGSL
    /// requires by default. A kernel that initialises its workgroup memory
    /// itself turns this off, so that a large tile is not written twice.
    pub zero_workgroup_memory: bool,
}

impl Options {
    /// No subgroup operations, workgroup memory zero-filled: WGSL's defaults.
    pub const PLAIN: Options = Options {
        subgroups: false,
        zero_workgroup_memory: true,
    };
}

/// One compiled kernel.
#[derive(Debug, Clone)]
pub struct Compiled {
    /// The entry point, which is also the `.spv` file stem and, upper-cased,
    /// the Rust constant.
    pub name: String,
    /// The constant's documentation line.
    pub doc: String,
    pub words: Vec<u32>,
    pub workgroup_size: [u32; 3],
}

/// Validates `source` (shown as `shown` in errors) and compiles its one
/// compute entry point `name`.
pub fn compile(
    source: &str,
    shown: &str,
    name: &str,
    options: Options,
) -> Result<Compiled, String> {
    check_name(name)?;
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error| error.emit_to_string_with_path(source, shown))?;
    let mut capabilities = Capabilities::PUSH_CONSTANT;
    if options.subgroups {
        capabilities |= Capabilities::SUBGROUP;
    }
    let info = Validator::new(ValidationFlags::all(), capabilities)
        .validate(&module)
        .map_err(|error| error.emit_to_string_with_path(source, shown))?;

    if module
        .entry_points
        .iter()
        .any(|entry| entry.workgroup_size_overrides.is_some())
    {
        return Err(format!(
            "{shown}: the workgroup size must be a constant, not a pipeline override"
        ));
    }
    let compute_entries: Vec<&str> = module
        .entry_points
        .iter()
        .filter(|entry| entry.stage == naga::ShaderStage::Compute)
        .map(|entry| entry.name.as_str())
        .collect();
    if compute_entries != [name] || module.entry_points.len() != 1 {
        return Err(format!(
            "{shown}: expected one compute entry point named `{name}`, found {compute_entries:?}"
        ));
    }

    let zero_initialize_workgroup_memory = if options.zero_workgroup_memory {
        spv::ZeroInitializeWorkgroupMemoryMode::Polyfill
    } else {
        spv::ZeroInitializeWorkgroupMemoryMode::None
    };
    let spv_options = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::empty(),
        bounds_check_policies: BoundsCheckPolicies {
            index: BoundsCheckPolicy::Restrict,
            // Guarded by the device's robust buffer access (module docs).
            buffer: BoundsCheckPolicy::Unchecked,
            image_load: BoundsCheckPolicy::Restrict,
            binding_array: BoundsCheckPolicy::Restrict,
        },
        zero_initialize_workgroup_memory,
        ..spv::Options::default()
    };
    let pipeline = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: name.to_string(),
    };
    let workgroup_size = module
        .entry_points
        .first()
        .map(|entry| entry.workgroup_size)
        .unwrap_or_default();
    let words = spv::write_vec(&module, &info, &spv_options, Some(&pipeline))
        .map_err(|error| format!("{shown}: SPIR-V output: {error}"))?;
    let words =
        strip_workgroup_array_strides(&words).map_err(|error| format!("{shown}: {error}"))?;
    let words = relax_atomic_semantics(&words).map_err(|error| format!("{shown}: {error}"))?;
    Ok(Compiled {
        name: name.to_string(),
        doc: String::new(),
        words,
        workgroup_size,
    })
}

/// Whether the generated list of every kernel exists in every build or only
/// in the crate's tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllKernels {
    TestsOnly,
    Always,
}

/// Writes each kernel's `.spv` and `OUT_DIR/kernels.rs`: one constant of
/// type `kernel_type` (a struct with `name`, `spirv` and `workgroup_size`
/// fields) per kernel, and `ALL`, every one of them in order.
pub fn write_table(
    out_dir: &Path,
    kernel_type: &str,
    kernels: &[Compiled],
    all: AllKernels,
) -> Result<(), String> {
    let mut table = String::from("// Generated by build.rs (hyprnux-camera-stack-kernel-build).\n");
    let mut constants = Vec::new();
    for kernel in kernels {
        let name = &kernel.name;
        let bytes: Vec<u8> = kernel.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let spv_path = out_dir.join(format!("{name}.spv"));
        std::fs::write(&spv_path, bytes)
            .map_err(|error| format!("cannot write {}: {error}", spv_path.display()))?;
        let constant = name.to_uppercase();
        let _ = writeln!(
            table,
            "/// {}\n\
             pub const {constant}: {kernel_type} = {kernel_type} {{ name: \"{name}\", \
             spirv: include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}.spv\")), \
             workgroup_size: {:?} }};",
            kernel.doc, kernel.workgroup_size
        );
        constants.push(constant);
    }
    let gate = match all {
        AllKernels::TestsOnly => "#[cfg(test)]\n",
        AllKernels::Always => "",
    };
    let _ = writeln!(
        table,
        "/// Every kernel of the crate, in build order.\n\
         {gate}pub const ALL: &[{kernel_type}] = &[{}];",
        constants.join(", ")
    );
    let table_path = out_dir.join("kernels.rs");
    std::fs::write(&table_path, table)
        .map_err(|error| format!("cannot write {}: {error}", table_path.display()))
}

/// Runs `spirv-val` for Vulkan 1.3 on `spirv` (little-endian words): `None`
/// when the validator is not installed, else its verdict with its message.
pub fn spirv_val(spirv: &[u8]) -> Option<Result<(), String>> {
    let mut child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let written = child
        .stdin
        .take()
        .map(|mut stdin| stdin.write_all(spirv))
        .transpose();
    let output = child.wait_with_output().ok()?;
    if let Err(error) = written {
        return Some(Err(format!("writing to spirv-val: {error}")));
    }
    if output.status.success() {
        Some(Ok(()))
    } else {
        let mut message = String::from_utf8_lossy(&output.stderr).into_owned();
        message.push_str(&String::from_utf8_lossy(&output.stdout));
        Some(Err(message))
    }
}

/// SPIR-V opcodes and operands the stride rewrite reads.
const HEADER_WORDS: usize = 5;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_DECORATE: u32 = 71;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const STORAGE_CLASS_WORKGROUP: u32 = 4;

/// SPIR-V opcodes and operands the atomic rewrite reads.
const OP_CONSTANT: u32 = 43;
const OP_ATOMIC_LOAD: u32 = 227;
const OP_ATOMIC_STORE: u32 = 228;
const OP_ATOMIC_EXCHANGE: u32 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
const OP_ATOMIC_COMPARE_EXCHANGE_WEAK: u32 = 231;
const OP_ATOMIC_I_INCREMENT: u32 = 232;
const OP_ATOMIC_XOR: u32 = 242;
/// The memory-order bits of a semantics value (Acquire, Release,
/// AcquireRelease, SequentiallyConsistent); none set is Relaxed.
const SEMANTICS_ORDER: u32 = 0x2 | 0x4 | 0x8 | 0x10;
/// The storage-class bits Vulkan refuses on a relaxed operation:
/// UniformMemory, WorkgroupMemory, ImageMemory, OutputMemory.
const SEMANTICS_STORAGE: u32 = 0x40 | 0x100 | 0x800 | 0x1000;
/// The header word holding the id bound.
const HEADER_BOUND: usize = 3;

/// One instruction: its opcode and its operands (the words after the first).
struct Instruction<'a> {
    opcode: u32,
    operands: &'a [u32],
    words: &'a [u32],
}

fn instructions(words: &[u32]) -> Result<Vec<Instruction<'_>>, String> {
    let mut rest = words
        .get(HEADER_WORDS..)
        .ok_or("the SPIR-V module is shorter than its header")?;
    let mut list = Vec::new();
    while let Some(&first) = rest.first() {
        let count = (first >> 16) as usize;
        if count == 0 || count > rest.len() {
            return Err(format!("malformed SPIR-V instruction word {first:#010x}"));
        }
        let (instruction, tail) = rest.split_at(count);
        list.push(Instruction {
            opcode: first & 0xFFFF,
            operands: &instruction[1..],
            words: instruction,
        });
        rest = tail;
    }
    Ok(list)
}

/// Drops `ArrayStride` from the array types that only Workgroup variables
/// use (see the module documentation).
fn strip_workgroup_array_strides(words: &[u32]) -> Result<Vec<u32>, String> {
    let list = instructions(words)?;
    let mut workgroup_pointees = Vec::new();
    let mut laid_out_uses = BTreeSet::new();
    let mut arrays = BTreeMap::new();
    let mut plain_types = BTreeSet::new();
    for instruction in &list {
        match (instruction.opcode, instruction.operands) {
            (OP_TYPE_POINTER, [_, class, pointee]) if *class == STORAGE_CLASS_WORKGROUP => {
                workgroup_pointees.push(*pointee);
            }
            (OP_TYPE_POINTER, [_, _, pointee]) => {
                laid_out_uses.insert(*pointee);
            }
            (OP_TYPE_STRUCT, [_, members @ ..]) => laid_out_uses.extend(members.iter().copied()),
            (OP_TYPE_ARRAY, [id, element, _]) => {
                arrays.insert(*id, *element);
                laid_out_uses.insert(*element);
            }
            (OP_TYPE_RUNTIME_ARRAY, [_, element]) => {
                laid_out_uses.insert(*element);
            }
            (OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR, [id, ..]) => {
                plain_types.insert(*id);
            }
            _ => {}
        }
    }
    let mut strip = BTreeSet::new();
    for pointee in workgroup_pointees {
        let Some(element) = arrays.get(&pointee) else {
            continue;
        };
        if laid_out_uses.contains(&pointee) {
            return Err(format!(
                "array type %{pointee} is used both by a Workgroup variable and by a type \
                 that needs its stride; declare a separate array type"
            ));
        }
        if !plain_types.contains(element) {
            return Err(format!(
                "workgroup array type %{pointee} has a composite element; only scalar or \
                 vector elements are supported"
            ));
        }
        strip.insert(pointee);
    }
    let mut output = words[..HEADER_WORDS].to_vec();
    for instruction in &list {
        let dropped = matches!(
            (instruction.opcode, instruction.operands),
            (OP_DECORATE, [target, DECORATION_ARRAY_STRIDE, _]) if strip.contains(target)
        );
        if !dropped {
            output.extend_from_slice(instruction.words);
        }
    }
    Ok(output)
}

/// The positions (in operands) of an atomic instruction's memory-semantics
/// ids; none for any other instruction.
fn semantics_operands(opcode: u32) -> &'static [usize] {
    match opcode {
        OP_ATOMIC_STORE => &[2],
        OP_ATOMIC_COMPARE_EXCHANGE | OP_ATOMIC_COMPARE_EXCHANGE_WEAK => &[4, 5],
        OP_ATOMIC_LOAD | OP_ATOMIC_EXCHANGE | OP_ATOMIC_I_INCREMENT..=OP_ATOMIC_XOR => &[4],
        _ => &[],
    }
}

/// Points every relaxed atomic's semantics operand that carries a
/// storage-class bit at a constant without it (see the module
/// documentation), adding that constant beside the original when the module
/// has none.
fn relax_atomic_semantics(words: &[u32]) -> Result<Vec<u32>, String> {
    let list = instructions(words)?;
    // Scalar 32-bit constants: id -> (type, value), and (type, value) -> id.
    let mut constants = BTreeMap::new();
    let mut by_value = BTreeMap::new();
    for instruction in &list {
        if let (OP_CONSTANT, [ty, id, value]) = (instruction.opcode, instruction.operands) {
            constants.insert(*id, (*ty, *value));
            by_value.entry((*ty, *value)).or_insert(*id);
        }
    }
    let mut bound = *words
        .get(HEADER_BOUND)
        .ok_or("the SPIR-V module is shorter than its header")?;
    // Original semantics id -> relaxed id, and the constants to add after
    // the original's declaration.
    let mut replace = BTreeMap::new();
    let mut added: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for instruction in &list {
        for &at in semantics_operands(instruction.opcode) {
            let id = *instruction
                .operands
                .get(at)
                .ok_or_else(|| format!("atomic opcode {} is too short", instruction.opcode))?;
            if replace.contains_key(&id) {
                continue;
            }
            let &(ty, value) = constants
                .get(&id)
                .ok_or_else(|| format!("atomic semantics %{id} is not a 32-bit constant"))?;
            if value & SEMANTICS_ORDER != 0 || value & SEMANTICS_STORAGE == 0 {
                continue;
            }
            let relaxed = value & !SEMANTICS_STORAGE;
            let target = match by_value.get(&(ty, relaxed)) {
                Some(&existing) => existing,
                None => {
                    let new_id = bound;
                    bound += 1;
                    by_value.insert((ty, relaxed), new_id);
                    added.entry(id).or_default().extend([
                        (4 << 16) | OP_CONSTANT,
                        ty,
                        new_id,
                        relaxed,
                    ]);
                    new_id
                }
            };
            replace.insert(id, target);
        }
    }
    let mut output = words[..HEADER_WORDS].to_vec();
    output[HEADER_BOUND] = bound;
    for instruction in &list {
        let positions = semantics_operands(instruction.opcode);
        if positions.is_empty() {
            output.extend_from_slice(instruction.words);
        } else {
            let mut rewritten = instruction.words.to_vec();
            for &at in positions {
                if let Some(&target) = replace.get(&rewritten[at + 1]) {
                    rewritten[at + 1] = target;
                }
            }
            output.extend_from_slice(&rewritten);
        }
        if let (OP_CONSTANT, [_, id, _]) = (instruction.opcode, instruction.operands) {
            if let Some(extra) = added.get(id) {
                output.extend_from_slice(extra);
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_resolve_defines() {
        let out = expand("a {{X}} b\n{{X}}{{X}}\n", "t", &[("X", "7u".into())]);
        assert_eq!(out.unwrap(), "a 7u b\n7u7u\n");
    }

    #[test]
    fn templates_refuse_unknown_names_and_directives() {
        let refused = [
            ("{{Y}}\n", "unknown define"),
            ("{{X\n", "unclosed"),
            ("//#if ON\n", "unknown directive"),
            ("  //#else\n", "unknown directive"),
        ];
        for (source, reason) in refused {
            let error = expand(source, "t", &[("X", "1".into())]).unwrap_err();
            assert!(error.contains(reason), "{source:?}: {error}");
        }
    }

    #[test]
    fn compile_refuses_a_misnamed_entry_point_and_accepts_subgroups_on_request() {
        let source = "@compute @workgroup_size(32)\nfn k(@builtin(subgroup_size) n: u32) {\n\
                      _ = subgroupAdd(n);\n}\n";
        assert!(compile(source, "k", "other", Options::PLAIN).is_err());
        assert!(compile(source, "k", "k", Options::PLAIN).is_err());
        let options = Options {
            subgroups: true,
            zero_workgroup_memory: false,
        };
        let compiled = compile(source, "k", "k", options).unwrap();
        assert_eq!(compiled.workgroup_size, [32, 1, 1]);
        let bytes: Vec<u8> = compiled
            .words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        if let Some(verdict) = spirv_val(&bytes) {
            verdict.unwrap();
        }
    }

    #[test]
    fn relaxed_atomics_lose_their_storage_class_bits() {
        let source = "var<workgroup> count: atomic<u32>;\n\
                      @group(0) @binding(0) var<storage, read_write> out: array<atomic<u32>>;\n\
                      @compute @workgroup_size(64)\n\
                      fn k(@builtin(local_invocation_index) i: u32) {\n\
                      if (i == 0u) { atomicStore(&count, 0u); }\nworkgroupBarrier();\n\
                      atomicAdd(&count, 256u);\nworkgroupBarrier();\n\
                      atomicMax(&out[0], atomicLoad(&count));\n\
                      _ = atomicExchange(&out[1], i);\n}\n";
        let compiled = compile(source, "k", "k", Options::PLAIN).unwrap();
        let list = instructions(&compiled.words).unwrap();
        let constants: BTreeMap<u32, u32> = list
            .iter()
            .filter_map(|i| match (i.opcode, i.operands) {
                (OP_CONSTANT, [_, id, value]) => Some((*id, *value)),
                _ => None,
            })
            .collect();
        let mut atomics = 0;
        for instruction in &list {
            for &at in semantics_operands(instruction.opcode) {
                let value = constants[&instruction.operands[at]];
                assert!(value & SEMANTICS_ORDER != 0 || value & SEMANTICS_STORAGE == 0);
                atomics += 1;
            }
        }
        assert!(atomics >= 5, "{atomics} atomics seen");
        let bytes: Vec<u8> = compiled
            .words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        if let Some(verdict) = spirv_val(&bytes) {
            verdict.unwrap();
        }
    }

    #[test]
    fn workgroup_array_strides_are_dropped() {
        let source = "var<workgroup> tile: array<u32, 64>;\n\
                      @group(0) @binding(0) var<storage, read_write> out: array<u32>;\n\
                      @compute @workgroup_size(64)\n\
                      fn k(@builtin(local_invocation_index) i: u32) {\n\
                      tile[i] = i;\nworkgroupBarrier();\nout[i] = tile[63u - i];\n}\n";
        let compiled = compile(source, "k", "k", Options::PLAIN).unwrap();
        let bytes: Vec<u8> = compiled
            .words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        if let Some(verdict) = spirv_val(&bytes) {
            verdict.unwrap();
        }
    }
}
