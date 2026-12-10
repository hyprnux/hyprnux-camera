//! Which build of a kernel module is loaded: the DKMS one or the kernel's
//! own.
//!
//! Behind the Intel CVS bridge the kernel's own `intel_cvs` and `ov08x40`
//! leave the camera light unlit, and the fixed drivers are built by DKMS for
//! one series of kernels. A machine that boots another kernel loads the
//! kernel's own drivers, and the camera light would not turn on.
//!
//! A module is taken for the DKMS build when both hold, and for the kernel's
//! own otherwise (a doubt is a refusal):
//!
//! - `<sys>/module/<module>/taint` reads and holds `O`, the flag of a module
//!   built outside the kernel's tree: the kernel's own modules are not;
//! - `<modules>/<release>/updates/dkms/` holds `<module>.ko`, `.ko.zst`,
//!   `.ko.xz` or `.ko.gz`, `<release>` being the running kernel's release:
//!   DKMS installed its build for this kernel, not for another one. When
//!   `<modules>/<release>` itself is absent (a system update replaced the
//!   kernel and removed the tree of the one still running, so the modules in
//!   memory are the ones loaded before the update), the `O` taint alone
//!   decides: a kernel's own module never holds it, and loading a module
//!   from outside the tree takes the modules' root. A `<modules>` that is not
//!   a folder, a `<modules>/<release>` that is not a folder and any other
//!   error reading them are refusals.
//!
//! The pair is not a proof of which file was loaded (a module built outside
//! the tree by another means also holds `O`), but a kernel's own module never
//! passes the first test and a build for another kernel never passes the
//! second. Nothing here is a setting: no file, option or variable of the
//! daemon changes what is accepted.

use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use thiserror::Error;

/// Where the kernel lists the loaded modules.
const SYS_MODULE: &str = "/sys/module";
/// The running kernel's release, one line.
const OSRELEASE: &str = "/proc/sys/kernel/osrelease";
/// Where the kernels' module trees are installed.
const KERNEL_MODULES: &str = "/usr/lib/modules";
/// Where DKMS installs its builds, under a kernel's tree.
const DKMS_FOLDER: &str = "updates/dkms";
/// How a module's file ends, whether compressed or not.
const FILE_ENDINGS: [&str; 4] = [".ko", ".ko.zst", ".ko.xz", ".ko.gz"];
/// The most bytes read of a release or of a taint: both are a few letters.
const MAX_RELEASE: usize = 128;
const MAX_TAINT: usize = 64;
/// The longest module name taken (the sensor crate's names are at most 32).
const MAX_MODULE_NAME: usize = 32;

/// A module that is not the DKMS build, and why.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{module} is not the DKMS build ({why})")]
pub struct DriverRefusal {
    pub module: String,
    pub why: String,
}

impl DriverRefusal {
    pub fn new(module: &str, why: impl Into<String>) -> DriverRefusal {
        DriverRefusal {
            module: module.to_owned(),
            why: why.into(),
        }
    }
}

/// The three places the origin of a module is read in. The real ones are
/// [`ModuleRoots::system`]; a test builds a tree in a folder of its own.
#[derive(Debug, Clone)]
pub struct ModuleRoots {
    /// `/sys/module`: one folder a loaded module.
    sys_module: PathBuf,
    /// The file that holds the running kernel's release.
    osrelease: PathBuf,
    /// `/usr/lib/modules`: one folder a kernel.
    kernel_modules: PathBuf,
}

impl ModuleRoots {
    pub fn new(sys_module: PathBuf, osrelease: PathBuf, kernel_modules: PathBuf) -> ModuleRoots {
        ModuleRoots {
            sys_module,
            osrelease,
            kernel_modules,
        }
    }

    /// The machine's own roots.
    pub fn system() -> ModuleRoots {
        ModuleRoots::new(
            PathBuf::from(SYS_MODULE),
            PathBuf::from(OSRELEASE),
            PathBuf::from(KERNEL_MODULES),
        )
    }

    /// `Ok` when every module of `modules` is the DKMS build; else the first
    /// that is not, with why. Names are the kernel's, `-` and `_` alike.
    pub fn check_dkms(&self, modules: &[&str]) -> Result<(), DriverRefusal> {
        for module in modules {
            self.check_one(module)
                .map_err(|why| DriverRefusal::new(module, why))?;
        }
        Ok(())
    }

    /// Whether `module` is loaded: its folder exists under `/sys/module`.
    /// A folder that is absent is `Ok(false)`; a name that is no module
    /// name, a root that cannot be read and any other error are a refusal
    /// (nothing says it is not loaded).
    pub fn is_loaded(&self, module: &str) -> Result<bool, DriverRefusal> {
        if !is_module_name(module) {
            return Err(DriverRefusal::new(
                module,
                format!("{module:?} is not a module name"),
            ));
        }
        let folder = self.sys_module.join(underscored(module));
        match std::fs::metadata(&folder) {
            Ok(meta) if meta.is_dir() => Ok(true),
            Ok(_) => Err(DriverRefusal::new(
                module,
                format!("{} is not a folder", folder.display()),
            )),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(DriverRefusal::new(
                module,
                format!("{}: {error}", folder.display()),
            )),
        }
    }

    fn check_one(&self, module: &str) -> Result<(), String> {
        if !is_module_name(module) {
            return Err(format!("{module:?} is not a module name"));
        }
        let loaded = self.sys_module.join(underscored(module));
        match std::fs::metadata(&loaded) {
            Ok(folder) if folder.is_dir() => {}
            Ok(_) => return Err(format!("{} is not a folder", loaded.display())),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(format!("not loaded: {} is absent", loaded.display()))
            }
            Err(error) => return Err(format!("{}: {error}", loaded.display())),
        }
        let taint_file = loaded.join("taint");
        let taint = read_small(&taint_file, MAX_TAINT)
            .map_err(|error| format!("{}: {error}", taint_file.display()))?;
        let taint = taint.trim_end_matches('\n');
        if !taint.bytes().all(|b| b.is_ascii_uppercase()) {
            return Err(format!(
                "{} holds {taint:?}, which is not taint letters",
                taint_file.display()
            ));
        }
        if !taint.contains('O') {
            return Err(format!(
                "its taint is {taint:?}, without O: it is built in the kernel's own tree"
            ));
        }
        let release = self.release()?;
        match std::fs::metadata(&self.kernel_modules) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Err(format!("{} is not a folder", self.kernel_modules.display())),
            Err(error) => return Err(format!("{}: {error}", self.kernel_modules.display())),
        }
        let tree = self.kernel_modules.join(&release);
        match std::fs::metadata(&tree) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Err(format!("{} is not a folder", tree.display())),
            // The system update that replaced the kernel removed the tree of
            // the one still running: the modules in memory are the ones DKMS
            // built, and the O taint above is what says so.
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(format!("{}: {error}", tree.display())),
        }
        let folder = tree.join(DKMS_FOLDER);
        let entries = match std::fs::read_dir(&folder) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(format!(
                    "no DKMS build for kernel {release}: {} is absent",
                    folder.display()
                ))
            }
            Err(error) => return Err(format!("{}: {error}", folder.display())),
        };
        let wanted = underscored(module);
        let built = entries.flatten().any(|entry| {
            let name = entry.file_name();
            let stem = name
                .to_str()
                .and_then(|name| FILE_ENDINGS.iter().find_map(|end| name.strip_suffix(end)));
            stem.is_some_and(|stem| underscored(stem) == wanted)
                && std::fs::metadata(entry.path()).is_ok_and(|meta| meta.is_file())
        });
        if built {
            Ok(())
        } else {
            Err(format!(
                "no DKMS build for kernel {release}: {module}.ko is not in {}",
                folder.display()
            ))
        }
    }

    /// The running kernel's release: one line of a release's characters,
    /// with no `/` and no `..`, so that it names one folder under the
    /// modules' root.
    fn release(&self) -> Result<String, String> {
        let text = read_small(&self.osrelease, MAX_RELEASE).map_err(|error| {
            format!(
                "the kernel release is unreadable: {}: {error}",
                self.osrelease.display()
            )
        })?;
        let release = text.strip_suffix('\n').unwrap_or(&text);
        let release_chars = release
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'));
        let starts_well = release
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric());
        if release_chars && starts_well && !release.contains("..") {
            Ok(release.to_owned())
        } else {
            Err(format!(
                "the kernel release {release:?} is not one line of a release name"
            ))
        }
    }
}

/// 1 to [`MAX_MODULE_NAME`] characters of `a-z`, `0-9`, `_` and `-`,
/// starting with a letter or a digit: what is joined to a path below.
fn is_module_name(name: &str) -> bool {
    let first = name
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    first
        && name.len() <= MAX_MODULE_NAME
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// The kernel spells a module's name with `_` where it was given `-`.
fn underscored(name: &str) -> String {
    name.replace('-', "_")
}

/// The text of `file`, at most `limit` bytes of UTF-8.
fn read_small(file: &Path, limit: usize) -> io::Result<String> {
    let mut bytes = Vec::new();
    File::open(file)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("over {limit} bytes"),
        ));
    }
    String::from_utf8(bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "not UTF-8 text"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RELEASE: &str = "7.3.6-arch1-2";

    fn fresh(name: &str) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write(file: &Path, text: &str) {
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }

    /// An empty tree: nothing loaded, the release written, no kernel folder.
    fn empty(name: &str) -> (PathBuf, ModuleRoots) {
        let root = fresh(name);
        write(&root.join("osrelease"), &format!("{RELEASE}\n"));
        let roots = ModuleRoots::new(
            root.join("sys/module"),
            root.join("osrelease"),
            root.join("lib/modules"),
        );
        (root, roots)
    }

    fn load(root: &Path, module: &str, taint: &str) {
        write(&root.join("sys/module").join(module).join("taint"), taint);
    }

    fn install(root: &Path, release: &str, file: &str) {
        write(
            &root
                .join("lib/modules")
                .join(release)
                .join("updates/dkms")
                .join(file),
            "module",
        );
    }

    /// The machine the guard is made for: both modules loaded out of tree,
    /// their files built for the running kernel.
    fn dkms(name: &str) -> (PathBuf, ModuleRoots) {
        let (root, roots) = empty(name);
        for module in ["intel_cvs", "ov08x40"] {
            load(&root, module, "OE\n");
            install(&root, RELEASE, &format!("{module}.ko.zst"));
        }
        (root, roots)
    }

    fn why(result: Result<(), DriverRefusal>) -> String {
        result.unwrap_err().to_string()
    }

    #[test]
    fn dkms_modules_are_accepted() {
        let (_root, roots) = dkms("modules-dkms");
        assert_eq!(roots.check_dkms(&["intel_cvs", "ov08x40"]), Ok(()));
        assert_eq!(roots.check_dkms(&["intel_cvs"]), Ok(()));
        // Nothing asked is nothing refused.
        assert_eq!(roots.check_dkms(&[]), Ok(()));
    }

    #[test]
    fn a_module_with_an_empty_taint_is_the_kernels_own() {
        let (root, roots) = dkms("modules-stock");
        load(&root, "intel_cvs", "\n");
        let text = why(roots.check_dkms(&["intel_cvs"]));
        assert!(
            text.starts_with("intel_cvs is not the DKMS build"),
            "{text}"
        );
        assert!(text.contains("without O"), "{text}");
        // The other module is still the DKMS one.
        assert_eq!(roots.check_dkms(&["ov08x40"]), Ok(()));
        // A taint that has other flags and no O is the kernel's own too.
        load(&root, "intel_cvs", "E\n");
        assert!(why(roots.check_dkms(&["intel_cvs"])).contains("without O"));
        // The first of the list that fails is named.
        let refusal = roots.check_dkms(&["ov08x40", "intel_cvs"]).unwrap_err();
        assert_eq!(refusal.module, "intel_cvs");
    }

    #[test]
    fn a_module_that_is_not_loaded_is_refused() {
        let (root, roots) = dkms("modules-not-loaded");
        write(&root.join("sys/module/videodev/taint"), "\n");
        let text = why(roots.check_dkms(&["ov02e10"]));
        assert!(text.contains("not loaded"), "{text}");
        // The folder without a taint file is a refusal too.
        std::fs::create_dir_all(root.join("sys/module/ov02e10")).unwrap();
        assert!(why(roots.check_dkms(&["ov02e10"])).contains("taint"));
        // No tree of modules at all.
        let nothing = ModuleRoots::new(
            root.join("absent"),
            root.join("osrelease"),
            root.join("lib/modules"),
        );
        assert!(why(nothing.check_dkms(&["intel_cvs"])).contains("not loaded"));
    }

    #[test]
    fn a_taint_that_is_not_letters_is_refused() {
        let (root, roots) = dkms("modules-taint-junk");
        for junk in ["oe\n", "O E\n", "O\u{0}", "1\n", "OE\nOE\n", "\u{ff}"] {
            load(&root, "intel_cvs", junk);
            let text = why(roots.check_dkms(&["intel_cvs"]));
            assert!(
                text.contains("not taint letters") || text.contains("UTF-8"),
                "{junk:?}: {text}"
            );
        }
        load(&root, "intel_cvs", &"O".repeat(MAX_TAINT + 1));
        assert!(why(roots.check_dkms(&["intel_cvs"])).contains("over"));
    }

    #[test]
    fn a_build_for_another_kernel_is_refused() {
        let (root, roots) = empty("modules-other-kernel");
        for module in ["intel_cvs", "ov08x40"] {
            load(&root, module, "OE\n");
            install(&root, "7.3.5-arch1-1", &format!("{module}.ko.zst"));
        }
        // The running kernel's tree is there, without a DKMS folder.
        std::fs::create_dir_all(root.join("lib/modules").join(RELEASE)).unwrap();
        let text = why(roots.check_dkms(&["intel_cvs", "ov08x40"]));
        assert!(
            text.contains("no DKMS build for kernel 7.3.6-arch1-2"),
            "{text}"
        );
        // The running kernel has a folder, without the module in it.
        install(&root, RELEASE, "ov08x40.ko.zst");
        let text = why(roots.check_dkms(&["intel_cvs"]));
        assert!(text.contains("intel_cvs.ko is not in"), "{text}");
        assert_eq!(roots.check_dkms(&["ov08x40"]), Ok(()));
    }

    #[test]
    fn a_running_kernel_whose_tree_is_gone_is_taken_on_its_taint() {
        // A system update replaced the kernel and removed the tree of the
        // one still running: the modules in memory are the DKMS ones.
        let (root, roots) = empty("modules-tree-gone");
        for module in ["intel_cvs", "ov08x40"] {
            load(&root, module, "OE\n");
        }
        // The modules' root is there, with another kernel's tree only.
        install(&root, "7.3.7-arch1-1", "intel_cvs.ko.zst");
        assert_eq!(roots.check_dkms(&["intel_cvs", "ov08x40"]), Ok(()));
        // Nothing under the modules' root at all, but the root itself.
        let (root, roots) = empty("modules-tree-gone-empty");
        load(&root, "intel_cvs", "O\n");
        std::fs::create_dir_all(root.join("lib/modules")).unwrap();
        assert_eq!(roots.check_dkms(&["intel_cvs"]), Ok(()));
    }

    #[test]
    fn a_kernels_own_module_is_refused_whether_its_tree_is_there_or_not() {
        let (root, roots) = empty("modules-tree-gone-stock");
        load(&root, "intel_cvs", "\n");
        load(&root, "ov08x40", "E\n");
        std::fs::create_dir_all(root.join("lib/modules")).unwrap();
        for module in ["intel_cvs", "ov08x40"] {
            let text = why(roots.check_dkms(&[module]));
            assert!(text.contains("without O"), "{module}: {text}");
        }
        // The tree of the running kernel is there, with the file in it.
        install(&root, RELEASE, "intel_cvs.ko.zst");
        let text = why(roots.check_dkms(&["intel_cvs"]));
        assert!(text.contains("without O"), "{text}");
    }

    #[test]
    fn a_tree_that_is_a_file_or_a_root_that_is_absent_is_refused() {
        let (root, roots) = empty("modules-tree-junk");
        load(&root, "intel_cvs", "OE\n");
        // No modules' root at all.
        let text = why(roots.check_dkms(&["intel_cvs"]));
        assert!(text.contains("lib/modules"), "{text}");
        // The modules' root is a file.
        write(&root.join("lib/modules"), "x");
        let text = why(roots.check_dkms(&["intel_cvs"]));
        assert!(text.contains("lib/modules is not a folder"), "{text}");
        // The running kernel's tree is a file.
        let (root, roots) = empty("modules-tree-file");
        load(&root, "intel_cvs", "OE\n");
        write(&root.join("lib/modules").join(RELEASE), "x");
        let text = why(roots.check_dkms(&["intel_cvs"]));
        assert!(text.contains("is not a folder"), "{text}");
        assert!(text.contains(RELEASE), "{text}");
    }

    #[test]
    fn each_ending_of_a_module_file_is_taken_and_no_other() {
        let (root, roots) = empty("modules-endings");
        load(&root, "intel_cvs", "OE\n");
        for file in [
            "intel_cvs.ko.bz2",
            "intel_cvs.ko.zst.bak",
            "xintel_cvs.ko",
            "intel_cvs",
        ] {
            install(&root, RELEASE, file);
            assert!(roots.check_dkms(&["intel_cvs"]).is_err(), "{file}");
        }
        // A folder is not a module file.
        std::fs::create_dir_all(
            root.join("lib/modules")
                .join(RELEASE)
                .join("updates/dkms/intel_cvs.ko.zst"),
        )
        .unwrap();
        assert!(roots.check_dkms(&["intel_cvs"]).is_err());
        for (at, ending) in [".ko", ".ko.zst", ".ko.xz", ".ko.gz"]
            .into_iter()
            .enumerate()
        {
            let (root, roots) = empty(&format!("modules-ending-{at}"));
            load(&root, "intel_cvs", "OE\n");
            install(&root, RELEASE, &format!("intel_cvs{ending}"));
            assert_eq!(roots.check_dkms(&["intel_cvs"]), Ok(()), "{ending}");
        }
    }

    #[test]
    fn a_release_that_cannot_be_read_or_names_no_folder_is_refused() {
        let (root, roots) = dkms("modules-release");
        let osrelease = root.join("osrelease");
        for bad in [
            "",
            "\n",
            "../7.3.6\n",
            "7.3.6/../..\n",
            "7.3.6/x\n",
            "7.3..6\n",
            ".\n",
            "-7.3.6\n",
            "7.3.6\n7.3.7\n",
            "7.3.6 arch\n",
            "7.3.6\u{0}\n",
        ] {
            write(&osrelease, bad);
            let text = why(roots.check_dkms(&["intel_cvs"]));
            assert!(text.contains("kernel release"), "{bad:?}: {text}");
        }
        write(&osrelease, &"7".repeat(MAX_RELEASE + 1));
        assert!(why(roots.check_dkms(&["intel_cvs"])).contains("unreadable"));
        // No file, and a folder in its place.
        let missing = ModuleRoots::new(
            root.join("sys/module"),
            root.join("no-osrelease"),
            root.join("lib/modules"),
        );
        assert!(why(missing.check_dkms(&["intel_cvs"])).contains("unreadable"));
        let folder = ModuleRoots::new(
            root.join("sys/module"),
            root.join("lib"),
            root.join("lib/modules"),
        );
        assert!(why(folder.check_dkms(&["intel_cvs"])).contains("unreadable"));
        // The same text without a trailing newline is a release.
        write(&osrelease, RELEASE);
        assert_eq!(roots.check_dkms(&["intel_cvs"]), Ok(()));
    }

    #[test]
    fn a_dash_and_an_underscore_are_one_module() {
        let (root, roots) = empty("modules-dash");
        load(&root, "intel_cvs", "OE\n");
        install(&root, RELEASE, "intel_cvs.ko.zst");
        assert_eq!(roots.check_dkms(&["intel-cvs"]), Ok(()));
        assert_eq!(roots.check_dkms(&["intel_cvs"]), Ok(()));
        // The file may be spelled with dashes while the module is not.
        let (root, roots) = empty("modules-dash-file");
        load(&root, "intel_cvs", "OE\n");
        install(&root, RELEASE, "intel-cvs.ko.xz");
        assert_eq!(roots.check_dkms(&["intel_cvs"]), Ok(()));
        assert_eq!(roots.check_dkms(&["intel-cvs"]), Ok(()));
    }

    #[test]
    fn a_name_that_could_leave_the_folder_is_refused_before_any_read() {
        let (_root, roots) = dkms("modules-names");
        for bad in [
            "",
            "..",
            "../intel_cvs",
            "intel/cvs",
            "-intel",
            "Intel_cvs",
            &"a".repeat(33),
        ] {
            let refusal = roots.check_dkms(&[bad]).unwrap_err();
            assert!(refusal.why.contains("not a module name"), "{bad:?}");
        }
    }

    #[test]
    fn a_module_is_loaded_when_its_folder_exists_and_not_when_it_is_absent() {
        let (root, roots) = empty("modules-loaded");
        assert_eq!(roots.is_loaded("intel_cvs"), Ok(false));
        load(&root, "intel_cvs", "\n");
        assert_eq!(roots.is_loaded("intel_cvs"), Ok(true));
        // A dash and an underscore are one module; no taint is asked.
        assert_eq!(roots.is_loaded("intel-cvs"), Ok(true));
        assert_eq!(roots.is_loaded("ov08x40"), Ok(false));
        // No tree of modules at all: nothing is loaded.
        let nothing = ModuleRoots::new(
            root.join("absent"),
            root.join("osrelease"),
            root.join("lib/modules"),
        );
        assert_eq!(nothing.is_loaded("intel_cvs"), Ok(false));
    }

    #[test]
    fn a_name_that_is_no_module_name_is_not_answered() {
        let (_root, roots) = dkms("modules-loaded-names");
        for bad in ["", "..", "../intel_cvs", "intel/cvs", "-intel", "Intel_cvs"] {
            let refusal = roots.is_loaded(bad).unwrap_err();
            assert!(refusal.why.contains("not a module name"), "{bad:?}");
        }
        assert!(roots.is_loaded(&"a".repeat(33)).is_err());
    }

    #[test]
    fn a_root_that_cannot_be_read_is_a_refusal_not_an_absence() {
        let (root, roots) = empty("modules-loaded-unreadable");
        // A file where the folder of modules should be: the lookup under it
        // fails with something other than "not found".
        let file = root.join("not-a-folder");
        write(&file, "x");
        let broken = ModuleRoots::new(file, root.join("osrelease"), root.join("lib"));
        let refusal = broken.is_loaded("intel_cvs").unwrap_err();
        assert_eq!(refusal.module, "intel_cvs");
        assert!(refusal.why.contains("not-a-folder"), "{}", refusal.why);
        // A module that is a file, not a folder, is no module either.
        write(&root.join("sys/module/intel_cvs"), "x");
        let refusal = roots.is_loaded("intel_cvs").unwrap_err();
        assert!(refusal.why.contains("not a folder"), "{}", refusal.why);
    }

    #[test]
    fn the_real_roots_are_the_machines() {
        let roots = ModuleRoots::system();
        assert_eq!(roots.sys_module, Path::new("/sys/module"));
        assert_eq!(roots.osrelease, Path::new("/proc/sys/kernel/osrelease"));
        assert_eq!(roots.kernel_modules, Path::new("/usr/lib/modules"));
    }
}
