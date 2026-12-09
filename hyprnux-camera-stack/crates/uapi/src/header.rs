//! A reader for the kernel UAPI headers under `/usr/include/linux`, used by the
//! tests to check the hand-written layouts and request numbers against the
//! headers of the machine that builds the crate.
//!
//! It reads what those headers use for an ioctl: `#define`s of integer
//! expressions (decimal, hex, character literals, `+`, `<<`, `|`, parentheses
//! and other defines), the `_IO`/`_IOW`/`_IOR`/`_IOWR` macros, and structs of
//! `__u8`..`__s64`, `char`, `unsigned long`, `enum` and pointer fields, arrays
//! of any rank, nested structs (named, from the same header set, or inline),
//! unions (named or anonymous), `struct timeval` and `struct timespec`, and
//! `__attribute__ ((packed))`, laid out with C's natural alignment on x86-64.
//! Anything else is refused with a message, so a header that grows a construct
//! this reader does not know fails the test instead of passing it.

use std::collections::HashMap;

/// One field of a struct layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Field {
    pub(crate) name: String,
    pub(crate) offset: usize,
    pub(crate) size: usize,
}

/// A struct's size and field offsets, as a C compiler for x86-64 lays it out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) size: usize,
    pub(crate) fields: Vec<Field>,
}

impl Layout {
    /// The offset of the field called `name`.
    pub(crate) fn offset(&self, name: &str) -> Option<usize> {
        self.fields
            .iter()
            .find(|field| field.name == name)
            .map(|field| field.offset)
    }
}

/// The defines and structs of one header (or of several read together).
#[derive(Debug)]
pub(crate) struct Header {
    defines: HashMap<String, String>,
    /// Struct name → (body between the braces, packed).
    structs: HashMap<String, (String, bool)>,
}

/// How deep named structs may nest inside one another.
const MAX_NESTING: usize = 8;

impl Header {
    /// Reads the header at `path`; `None`, with a message, when it is absent
    /// (a build machine without the kernel headers skips the check).
    pub(crate) fn read(path: &str) -> Option<Self> {
        Self::read_all(&[path])
    }

    /// Reads several headers as one (a struct of one may use another's).
    pub(crate) fn read_all(paths: &[&str]) -> Option<Self> {
        let mut text = String::new();
        for path in paths {
            match std::fs::read_to_string(path) {
                Ok(part) => text.push_str(&part),
                Err(error) => {
                    eprintln!("skipped: cannot read {path}: {error}");
                    return None;
                }
            }
            text.push('\n');
        }
        Some(Self::parse(&text))
    }

    /// Parses header text.
    pub(crate) fn parse(text: &str) -> Self {
        let text = strip_comments(text).replace("\\\n", " ");
        let mut defines = HashMap::new();
        let mut code = String::new();
        for line in text.lines() {
            let trimmed = line.trim();
            // `#define` and `#  define` (indented under a condition).
            let directive = trimmed.strip_prefix('#').map(str::trim_start);
            if let Some(rest) = directive.and_then(|d| d.strip_prefix("define")) {
                let rest = rest.trim_start();
                let name_end = rest
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(rest.len());
                let (name, value) = rest.split_at(name_end);
                // A function-like macro (`NAME(`) is not a constant.
                if !value.starts_with('(') {
                    defines.insert(name.to_owned(), value.trim().to_owned());
                }
            } else if !trimmed.starts_with('#') {
                code.push_str(line);
                code.push('\n');
            }
        }
        let mut structs = HashMap::new();
        let mut rest = code.as_str();
        while let Some(at) = rest.find("struct ") {
            rest = &rest[at + "struct ".len()..];
            let name_end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            let (name, after) = rest.split_at(name_end);
            let after = after.trim_start();
            if let Some(body) = after.strip_prefix('{') {
                if let Some(end) = matching_brace(body) {
                    let tail = body[end + 1..].trim_start();
                    let packed = starts_with_packed(tail);
                    structs.insert(name.to_owned(), (body[..end].to_owned(), packed));
                    rest = &body[end + 1..];
                    continue;
                }
            }
            rest = after;
        }
        Self { defines, structs }
    }

    /// The integer value of the define `name`.
    pub(crate) fn constant(&self, name: &str) -> Result<u64, String> {
        self.evaluate(name, 0)
    }

    /// The request number the define `name` (an `_IO*` macro) expands to.
    pub(crate) fn ioctl(&self, name: &str) -> Result<u32, String> {
        let value = self
            .defines
            .get(name)
            .ok_or_else(|| format!("no #define {name}"))?;
        let open = value
            .find('(')
            .ok_or_else(|| format!("{name} = {value}: not an _IO macro"))?;
        let (direction, takes_type) = match value[..open].trim() {
            "_IO" => (0u32, false),
            "_IOW" => (1, true),
            "_IOR" => (2, true),
            "_IOWR" => (3, true),
            other => return Err(format!("{name}: unknown macro {other}")),
        };
        let arguments = value[open + 1..]
            .strip_suffix(')')
            .ok_or_else(|| format!("{name} = {value}: unbalanced"))?;
        let arguments: Vec<&str> = arguments.split(',').map(str::trim).collect();
        let expected = if takes_type { 3 } else { 2 };
        if arguments.len() != expected {
            return Err(format!("{name} = {value}: {} arguments", arguments.len()));
        }
        let base = self.expression(arguments[0], 0)?;
        let number = self.expression(arguments[1], 0)?;
        let size = if takes_type {
            self.type_size(arguments[2])?
        } else {
            0
        };
        if base > 0xff || number > 0xff || size > 0x3fff {
            return Err(format!("{name}: a field does not fit the request layout"));
        }
        // _IOC(dir, type, nr, size) on x86-64: dir << 30 | size << 16 |
        // type << 8 | nr.
        Ok(direction << 30 | (size as u32) << 16 | (base as u32) << 8 | number as u32)
    }

    /// The layout of `struct name`.
    pub(crate) fn layout(&self, name: &str) -> Result<Layout, String> {
        self.named(name, 0).map(|(layout, _)| layout)
    }

    /// The layout and alignment of the named struct.
    fn named(&self, name: &str, depth: usize) -> Result<(Layout, usize), String> {
        if depth > MAX_NESTING {
            return Err(format!("struct {name}: structs nest too deep"));
        }
        let (body, packed) = self
            .structs
            .get(name)
            .ok_or_else(|| format!("no struct {name}"))?;
        self.aggregate(name, body, *packed, false, depth)
            .and_then(|(layout, align)| {
                if layout.fields.is_empty() {
                    Err(format!("struct {name} has no field"))
                } else {
                    Ok((layout, align))
                }
            })
    }

    /// Lays out a struct or union body: its fields (an anonymous member's
    /// fields flattened into it at their offsets) and its alignment.
    fn aggregate(
        &self,
        name: &str,
        body: &str,
        packed: bool,
        union: bool,
        depth: usize,
    ) -> Result<(Layout, usize), String> {
        let mut offset = 0usize;
        let mut size = 0usize;
        let mut alignment = 1usize;
        let mut fields = Vec::new();
        for declaration in split_top_level(body, name)? {
            let member = self.member(name, declaration, depth)?;
            let align = if packed { 1 } else { member.align };
            let at = if union {
                0
            } else {
                offset.next_multiple_of(align)
            };
            alignment = alignment.max(align);
            match member.name {
                Some(field) => fields.push(Field {
                    name: field,
                    offset: at,
                    size: member.size,
                }),
                None => fields.extend(member.inner.into_iter().map(|inner| Field {
                    offset: inner.offset + at,
                    ..inner
                })),
            }
            offset = at + member.size;
            size = size.max(offset);
        }
        Ok((
            Layout {
                size: size.next_multiple_of(alignment),
                fields,
            },
            alignment,
        ))
    }

    /// One member declaration of a struct or union body.
    fn member(&self, owner: &str, declaration: &str, depth: usize) -> Result<Member, String> {
        let unreadable = || format!("struct {owner}: cannot read `{declaration}`");
        // An inline aggregate: `union { ... } name` or `struct { ... }`.
        if let Some(open) = declaration.find('{') {
            let close = matching_brace(&declaration[open + 1..]).ok_or_else(unreadable)? + open + 1;
            let union = match declaration[..open].trim() {
                "union" => true,
                "struct" => false,
                _ => return Err(unreadable()),
            };
            let mut tail = declaration[close + 1..].trim();
            let packed = starts_with_packed(tail);
            if packed {
                tail = tail[tail.find("))").ok_or_else(unreadable)? + 2..].trim();
            }
            let (inner, align) =
                self.aggregate(owner, &declaration[open + 1..close], packed, union, depth)?;
            let (field, count) = self.declarator(tail, owner)?;
            return Ok(Member {
                name: (!field.is_empty()).then(|| field.to_owned()),
                size: inner.size * count,
                align,
                inner: inner.fields,
            });
        }
        if declaration.contains("__attribute__") {
            return Err(format!(
                "struct {owner}: unknown attribute in `{declaration}`"
            ));
        }
        // A pointer: its size whatever it points to.
        if let Some(star) = declaration.rfind('*') {
            let (field, count) = self.declarator(declaration[star + 1..].trim(), owner)?;
            return Ok(Member {
                name: Some(field.to_owned()),
                size: 8 * count,
                align: 8,
                inner: Vec::new(),
            });
        }
        let (type_name, declarator) = declaration
            .rsplit_once(char::is_whitespace)
            .ok_or_else(unreadable)?;
        let (size, align) = self.type_shape(type_name.trim(), depth)?;
        let (field, count) = self.declarator(declarator, owner)?;
        Ok(Member {
            name: Some(field.to_owned()),
            size: size * count,
            align,
            inner: Vec::new(),
        })
    }

    /// A declarator's name and element count (the product of its array
    /// lengths, any rank).
    fn declarator<'d>(&self, declarator: &'d str, owner: &str) -> Result<(&'d str, usize), String> {
        let (field, mut dimensions) = match declarator.find('[') {
            Some(at) => (declarator[..at].trim(), &declarator[at..]),
            None => (declarator.trim(), ""),
        };
        if field.contains(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            return Err(format!("struct {owner}: cannot read `{declarator}`"));
        }
        let mut count = 1usize;
        while let Some(rest) = dimensions.strip_prefix('[') {
            let end = rest
                .find(']')
                .ok_or_else(|| format!("struct {owner}: cannot read `{declarator}`"))?;
            count *= self.expression(&rest[..end], 0)? as usize;
            dimensions = rest[end + 1..].trim_start();
        }
        if !dimensions.is_empty() {
            return Err(format!("struct {owner}: cannot read `{declarator}`"));
        }
        Ok((field, count))
    }

    /// The size and alignment of a named type.
    fn type_shape(&self, type_name: &str, depth: usize) -> Result<(usize, usize), String> {
        let type_name = type_name.split_whitespace().collect::<Vec<_>>().join(" ");
        if let Some(name) = type_name.strip_prefix("struct ") {
            // From <sys/time.h>, outside the kernel headers: two 8-byte
            // fields on x86-64.
            if name == "timeval" || name == "timespec" {
                return Ok((16, 8));
            }
            let (layout, align) = self.named(name, depth + 1)?;
            return Ok((layout.size, align));
        }
        if type_name.starts_with("enum ") {
            return Ok((4, 4));
        }
        scalar_size(&type_name)
            .map(|size| (size, size))
            .ok_or_else(|| format!("unknown type `{type_name}`"))
    }

    /// The size of an `_IO*` macro's type argument.
    fn type_size(&self, argument: &str) -> Result<u64, String> {
        self.type_shape(argument, 0).map(|(size, _)| size as u64)
    }

    fn evaluate(&self, name: &str, depth: usize) -> Result<u64, String> {
        if depth > 16 {
            return Err(format!("{name}: defines nest too deep"));
        }
        let value = self
            .defines
            .get(name)
            .ok_or_else(|| format!("no #define {name}"))?;
        self.expression(value, depth + 1)
    }

    /// Evaluates `|` of `<<` of numbers, character literals, defines and
    /// parenthesised expressions.
    fn expression(&self, text: &str, depth: usize) -> Result<u64, String> {
        let tokens = tokenize(text)?;
        let mut parser = Parser {
            header: self,
            tokens: &tokens,
            at: 0,
            depth,
        };
        let value = parser.or()?;
        if parser.at != tokens.len() {
            return Err(format!("`{text}`: trailing tokens"));
        }
        Ok(value)
    }
}

/// One member of a struct or union: its name (`None` for an anonymous
/// aggregate, whose `inner` fields are flattened into the owner), size and
/// alignment.
struct Member {
    name: Option<String>,
    size: usize,
    align: usize,
    inner: Vec<Field>,
}

/// The size (and alignment) of a UAPI scalar type on x86-64.
fn scalar_size(type_name: &str) -> Option<usize> {
    match type_name {
        "__u8" | "__s8" | "char" => Some(1),
        "__u16" | "__s16" => Some(2),
        "__u32" | "__s32" | "int" | "unsigned int" => Some(4),
        "__u64" | "__s64" | "unsigned long" | "long" => Some(8),
        _ => None,
    }
}

/// The index of the `}` closing a block whose `{` precedes `text`.
fn matching_brace(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (at, c) in text.char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => return Some(at),
            '}' => depth -= 1,
            _ => {}
        }
    }
    None
}

/// Whether `text` starts with `__attribute__ ((packed))` (any spacing).
fn starts_with_packed(text: &str) -> bool {
    let compact: String = text
        .chars()
        .take(40)
        .filter(|c| !c.is_whitespace())
        .collect();
    compact.starts_with("__attribute__((packed))")
}

/// The member declarations of a body, split at the `;` outside nested
/// blocks.
fn split_top_level<'b>(body: &'b str, owner: &str) -> Result<Vec<&'b str>, String> {
    let mut declarations = Vec::new();
    let mut depth = 0usize;
    let mut start = 0;
    for (at, c) in body.char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| format!("struct {owner}: unbalanced braces"))?;
            }
            ';' if depth == 0 => {
                let declaration = body[start..at].trim();
                if !declaration.is_empty() {
                    declarations.push(declaration);
                }
                start = at + 1;
            }
            _ => {}
        }
    }
    if !body[start..].trim().is_empty() || depth != 0 {
        return Err(format!("struct {owner}: a declaration lacks its `;`"));
    }
    Ok(declarations)
}

/// The text with `/* */` and `//` comments removed.
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        let block = rest.find("/*");
        let line = rest.find("//");
        match (block, line) {
            (Some(b), l) if l.is_none_or(|l| b < l) => {
                out.push_str(&rest[..b]);
                match rest[b + 2..].find("*/") {
                    Some(end) => rest = &rest[b + 2 + end + 2..],
                    None => return out,
                }
            }
            (_, Some(l)) => {
                out.push_str(&rest[..l]);
                match rest[l..].find('\n') {
                    Some(end) => rest = &rest[l + end..],
                    None => return out,
                }
            }
            _ => {
                out.push_str(rest);
                return out;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Number(u64),
    Name(String),
    Shift,
    Plus,
    Or,
    Open,
    Close,
}

fn tokenize(text: &str) -> Result<Vec<Token>, String> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        match c {
            b' ' | b'\t' | b'\n' => i += 1,
            b'(' => {
                tokens.push(Token::Open);
                i += 1;
            }
            b')' => {
                tokens.push(Token::Close);
                i += 1;
            }
            b'+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            b'|' => {
                tokens.push(Token::Or);
                i += 1;
            }
            b'<' if bytes.get(i + 1) == Some(&b'<') => {
                tokens.push(Token::Shift);
                i += 2;
            }
            b'\'' => {
                if bytes.get(i + 2) != Some(&b'\'') {
                    return Err(format!("`{text}`: unsupported character literal"));
                }
                tokens.push(Token::Number(u64::from(bytes[i + 1])));
                i += 3;
            }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                let literal = text[start..i].trim_end_matches(['u', 'U', 'l', 'L']);
                let value = match literal.strip_prefix("0x").or(literal.strip_prefix("0X")) {
                    Some(hex) => u64::from_str_radix(hex, 16),
                    None => literal.parse(),
                }
                .map_err(|error| format!("`{text}`: {error}"))?;
                tokens.push(Token::Number(value));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                tokens.push(Token::Name(text[start..i].to_owned()));
            }
            _ => return Err(format!("`{text}`: unsupported character `{}`", c as char)),
        }
    }
    Ok(tokens)
}

struct Parser<'h, 't> {
    header: &'h Header,
    tokens: &'t [Token],
    at: usize,
    depth: usize,
}

impl Parser<'_, '_> {
    fn or(&mut self) -> Result<u64, String> {
        let mut value = self.shift()?;
        while self.tokens.get(self.at) == Some(&Token::Or) {
            self.at += 1;
            value |= self.shift()?;
        }
        Ok(value)
    }

    fn shift(&mut self) -> Result<u64, String> {
        let mut value = self.sum()?;
        while self.tokens.get(self.at) == Some(&Token::Shift) {
            self.at += 1;
            let amount = self.sum()?;
            if amount >= 64 {
                return Err(format!("shift by {amount}"));
            }
            value <<= amount;
        }
        Ok(value)
    }

    /// `+` binds tighter than `<<` in C.
    fn sum(&mut self) -> Result<u64, String> {
        let mut value = self.primary()?;
        while self.tokens.get(self.at) == Some(&Token::Plus) {
            self.at += 1;
            value = value
                .checked_add(self.primary()?)
                .ok_or_else(|| "sum overflows".to_owned())?;
        }
        Ok(value)
    }

    fn primary(&mut self) -> Result<u64, String> {
        let token = self
            .tokens
            .get(self.at)
            .ok_or_else(|| "expression ends early".to_owned())?
            .clone();
        self.at += 1;
        match token {
            Token::Number(value) => Ok(value),
            Token::Name(name) => self.header.evaluate(&name, self.depth),
            Token::Open => {
                let value = self.or()?;
                if self.tokens.get(self.at) != Some(&Token::Close) {
                    return Err("unbalanced parentheses".to_owned());
                }
                self.at += 1;
                Ok(value)
            }
            other => Err(format!("unexpected {other:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r"
/* A comment with a struct inside: struct fake { __u8 x; }; */
#define BASE 'q' // trailing comment
#define FLAG_A (1 << 0)
#define FLAG_B (2 << 0)
#define FLAG_AB \
	(FLAG_A | FLAG_B)
#define NAME_LEN 0x10
#define FUNCTION_LIKE(x) (x)
struct sample {
	__u8 tag;
	__u32 count;
	char name[NAME_LEN];
	__u64 address;
	__s16 tail;
};
#define SAMPLE_IOW _IOW(BASE, 7, struct sample)
#define SAMPLE_IOWR _IOWR(BASE, 8, __u32)
#define SAMPLE_IO _IO(BASE, 9)
";

    #[test]
    fn constants_follow_defines_and_operators() {
        let header = Header::parse(SAMPLE);
        assert_eq!(header.constant("BASE").unwrap(), u64::from(b'q'));
        assert_eq!(header.constant("FLAG_AB").unwrap(), 3);
        assert_eq!(header.constant("NAME_LEN").unwrap(), 16);
        assert!(header.constant("FUNCTION_LIKE").is_err());
        assert!(header.constant("MISSING").is_err());
    }

    #[test]
    fn layouts_use_natural_alignment() {
        let header = Header::parse(SAMPLE);
        let layout = header.layout("sample").unwrap();
        assert_eq!(layout.offset("tag"), Some(0));
        assert_eq!(layout.offset("count"), Some(4));
        assert_eq!(layout.offset("name"), Some(8));
        assert_eq!(layout.offset("address"), Some(24));
        assert_eq!(layout.offset("tail"), Some(32));
        assert_eq!(layout.size, 40);
        assert!(header.layout("fake").is_err());
    }

    #[test]
    fn request_numbers_follow_the_ioc_encoding() {
        let header = Header::parse(SAMPLE);
        let base = u32::from(b'q') << 8;
        assert_eq!(
            header.ioctl("SAMPLE_IOW").unwrap(),
            1 << 30 | 40 << 16 | base | 7
        );
        assert_eq!(
            header.ioctl("SAMPLE_IOWR").unwrap(),
            3 << 30 | 4 << 16 | base | 8
        );
        assert_eq!(header.ioctl("SAMPLE_IO").unwrap(), base | 9);
        assert!(header.ioctl("FLAG_A").is_err());
    }

    /// A changed field type changes the layout: the check is not vacuous.
    #[test]
    fn a_changed_type_changes_the_layout() {
        let header = Header::parse(&SAMPLE.replace("__u32 count", "__u64 count"));
        let layout = header.layout("sample").unwrap();
        assert_eq!(layout.offset("count"), Some(8));
        assert_ne!(layout.size, 40);
    }

    #[test]
    fn unknown_constructs_are_refused() {
        let header = Header::parse(
            "struct odd { float x; };\nstruct bits { __u32 a : 1; };\n\
             struct aligned { __u32 a; } __attribute__ ((aligned(8)));\n\
             struct loop_a { struct loop_b b; };\nstruct loop_b { struct loop_a a; };",
        );
        assert!(header.layout("odd").is_err());
        assert!(header.layout("bits").is_err());
        assert!(header.layout("loop_a").is_err());
        // An attribute other than `packed` after the brace is not read as
        // packed: the layout stays natural, which the size checks then catch.
        assert_eq!(header.layout("aligned").unwrap().size, 4);
    }

    const NESTED: &str = r"
#define BASE 0x200
#define NEXT (BASE + 3)
struct inner { __u16 a; __u32 b; } __attribute__ ((packed));
struct outer {
	__u8 tag;
	struct inner in;
	union {
		__u32 offset;
		unsigned long userptr;
		struct inner *planes;
	} m;
	union {
		__u32 ycbcr;
		__u32 hsv;
	};
	struct timeval stamp;
	__u16 lines[2][3];
	char *name;
};
";

    #[test]
    fn nested_unions_pointers_and_packed_structs() {
        let header = Header::parse(NESTED);
        assert_eq!(header.constant("NEXT").unwrap(), 0x203);
        assert_eq!(header.layout("inner").unwrap().size, 6);
        let outer = header.layout("outer").unwrap();
        assert_eq!(outer.offset("in"), Some(1));
        assert_eq!(outer.offset("m"), Some(8));
        assert_eq!(outer.offset("ycbcr"), Some(16));
        assert_eq!(outer.offset("hsv"), Some(16));
        assert_eq!(outer.offset("stamp"), Some(24));
        assert_eq!(outer.offset("lines"), Some(40));
        assert_eq!(outer.offset("name"), Some(56));
        assert_eq!(outer.size, 64);
    }
}
