//! Install or remove the one OpenFX bundle shipped with this copy of DoubleFish.
//! The elevated process resolves both paths itself. It accepts a verb only.

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

const INSTALL: &str = "--install-resolve-plugin";
const REMOVE: &str = "--remove-resolve-plugin";
const BUNDLE: &str = "DoubleFish.ofx.bundle";
const VERSION: &str = "Contents/Resources/version.txt";
#[cfg(target_os = "macos")]
const BINARY: &str = "Contents/MacOS/DoubleFish.ofx";
#[cfg(not(target_os = "macos"))]
const BINARY: &str = "Contents/Win64/DoubleFish.ofx";

/// A request already confirmed in the Tools menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Install,
    Remove,
}

/// The full path shown in the confirmation dialog, independent of environment overrides.
pub fn destination() -> &'static Path {
    #[cfg(windows)]
    return Path::new(r"C:\Program Files\Common Files\OFX\Plugins\DoubleFish.ofx.bundle");
    #[cfg(not(windows))]
    Path::new("/Library/OFX/Plugins/DoubleFish.ofx.bundle")
}

fn packaged_bundle() -> io::Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let directory = exe
        .parent()
        .ok_or_else(|| io::Error::other("Missing application directory."))?;
    #[cfg(target_os = "macos")]
    let directory = directory
        .parent()
        .ok_or_else(|| io::Error::other("Missing Contents directory."))?
        .join("Resources");
    Ok(directory.join(BUNDLE))
}

#[cfg(windows)]
fn is_reparse_point(attributes: u32) -> bool {
    // Includes directory junctions, mount points and other reparse points.
    attributes & 0x400 != 0
}

fn is_link(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        is_reparse_point(meta.file_attributes())
    }
    #[cfg(not(windows))]
    meta.is_symlink()
}

fn unsafe_entry(path: &Path) -> io::Error {
    io::Error::other(format!(
        "Refusing an unexpected or linked plugin path: {}",
        path.display()
    ))
}

/// Check ancestors from the root down so a link is rejected before resolving its children.
fn directory(path: &Path, create: bool) -> io::Result<bool> {
    if !path.is_absolute() || path.components().any(|c| c == std::path::Component::ParentDir) {
        return Err(unsafe_entry(path));
    }
    for folder in path.ancestors().collect::<Vec<_>>().into_iter().rev() {
        match fs::symlink_metadata(folder) {
            Ok(meta) if is_link(&meta) || !meta.is_dir() => return Err(unsafe_entry(folder)),
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                if !create {
                    return Ok(false);
                }
                fs::create_dir(folder)?;
            }
            Err(error) => return Err(error),
        }
    }
    Ok(true)
}

/// Never follow links or remove unfamiliar contents during an upgrade or uninstall.
fn inspect_tree(root: &Path, folder: &Path) -> io::Result<()> {
    let files = [
        BINARY,
        VERSION,
        #[cfg(target_os = "macos")]
        "Contents/Info.plist",
        #[cfg(target_os = "macos")]
        "Contents/_CodeSignature/CodeResources",
    ];
    for entry in fs::read_dir(folder)? {
        let path = entry?.path();
        let relative = path.strip_prefix(root).map_err(|_| unsafe_entry(&path))?;
        let meta = fs::symlink_metadata(&path)?;
        if is_link(&meta) {
            return Err(unsafe_entry(&path));
        }
        if meta.is_dir()
            && files
                .iter()
                .any(|file| Path::new(file).starts_with(relative) && Path::new(file) != relative)
        {
            inspect_tree(root, &path)?;
        } else if !meta.is_file() || !files.iter().any(|file| Path::new(file) == relative) {
            return Err(unsafe_entry(&path));
        }
    }
    Ok(())
}

fn version(bundle: &Path) -> io::Result<String> {
    let path = bundle.join(VERSION);
    let meta = fs::symlink_metadata(&path)?;
    if is_link(&meta) || !meta.is_file() || meta.len() > 128 {
        return Err(unsafe_entry(&path));
    }
    let mut text = String::new();
    fs::File::open(&path)?.take(129).read_to_string(&mut text)?;
    let version = text.trim();
    if version.is_empty()
        || !version
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b".-+".contains(&c))
    {
        return Err(io::Error::other("Invalid plugin version."));
    }
    Ok(version.to_owned())
}

fn check_package(bundle: &Path) -> io::Result<()> {
    if !directory(bundle, false)? {
        return Err(io::Error::other(format!(
            "Missing {}. Extract the complete DoubleFish package.",
            bundle.display()
        )));
    }
    inspect_tree(bundle, bundle)?;
    version(bundle)?;
    let binary = bundle.join(BINARY);
    let meta = fs::symlink_metadata(&binary)?;
    if is_link(&meta) || !meta.is_file() || meta.len() == 0 {
        return Err(unsafe_entry(&binary));
    }
    Ok(())
}

fn status_at(bundle: &Path) -> String {
    let current = env!("CARGO_PKG_VERSION");
    match directory(bundle, false) {
        Ok(false) => "Not installed".into(),
        Err(_) => "Cannot inspect the plugin folder".into(),
        Ok(true) => match directory(&bundle.join("Contents/Resources"), false).and_then(|_| version(bundle)) {
            Ok(found) if found == current => format!("Installed {found}"),
            Ok(found) => format!("Installed {found}, this DoubleFish has {current}"),
            Err(_) => "Installed (version unavailable)".into(),
        },
    }
}

/// The installed version line in the plugin menu.
pub fn status() -> String {
    status_at(destination())
}

#[cfg(not(target_os = "macos"))]
fn stage(source: &Path, next: &Path) -> io::Result<()> {
    for relative in [BINARY, VERSION] {
        let path = next.join(relative);
        fs::create_dir_all(path.parent().unwrap())?;
        let mut options = fs::OpenOptions::new();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
        }
        let mut input = options.open(source.join(relative))?;
        let meta = input.metadata()?;
        if is_link(&meta) || !meta.is_file() {
            return Err(unsafe_entry(&source.join(relative)));
        }
        io::copy(&mut input, &mut fs::File::create_new(path)?)?;
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn stage(source: &Path, next: &Path) -> io::Result<()> {
    use std::os::unix::fs::{chown, MetadataExt, PermissionsExt};
    use std::process::Command;
    if !Command::new("/usr/bin/ditto")
        .arg("--noacl")
        .arg(source)
        .arg(next)
        .status()?
        .success()
    {
        return Err(io::Error::other("Could not copy the plugin bundle."));
    }
    check_package(next)?;
    // ditto preserves the source's ownership and modes. Publish only files
    // owned by the installer, even if the download was writable by others.
    let owner = fs::metadata(next.parent().unwrap())?;
    let mut pending = vec![next.to_path_buf()];
    while let Some(path) = pending.pop() {
        let meta = fs::symlink_metadata(&path)?;
        if !meta.is_dir() && !meta.is_file() {
            return Err(unsafe_entry(&path));
        }
        if meta.uid() != owner.uid() || meta.gid() != owner.gid() {
            chown(&path, Some(owner.uid()), Some(owner.gid()))?;
        }
        let mode = if meta.is_dir() || path == next.join(BINARY) {
            0o755
        } else {
            0o644
        };
        fs::set_permissions(&path, fs::Permissions::from_mode(mode))?;
        if meta.is_dir() {
            for entry in fs::read_dir(&path)? {
                pending.push(entry?.path());
            }
        }
    }
    // Remove only the quarantine attribute of this newly copied bundle. A local
    // build may not carry that attribute anywhere in the bundle.
    let attrs = Command::new("/usr/bin/xattr").arg("-lr").arg(next).output()?;
    if !attrs.status.success() {
        return Err(io::Error::other("Could not inspect plugin attributes."));
    }
    if String::from_utf8_lossy(&attrs.stdout).contains("com.apple.quarantine:")
        && !Command::new("/usr/bin/xattr")
            .args(["-rd", "com.apple.quarantine"])
            .arg(next)
            .status()?
            .success()
    {
        return Err(io::Error::other(
            "Could not clear the installed plugin's quarantine attribute.",
        ));
    }
    Ok(())
}

/// The test seam. Only the fixed bundle name can be changed inside a plugin folder.
fn change(action: Action, source: &Path, plugins: &Path) -> io::Result<()> {
    let installed = plugins.join(BUNDLE);
    let exists = directory(&installed, false)?;
    if exists {
        inspect_tree(&installed, &installed)?;
    }
    if action == Action::Remove {
        if exists {
            fs::remove_dir_all(&installed)?;
        }
        return Ok(());
    }
    check_package(source)?;
    directory(plugins, true)?;
    // Stage alongside the final bundle so the renames stay on one volume. No
    // pre-existing work directory is ever reused or cleaned up.
    let work = plugins.join(format!(".doublefish-install-{}", std::process::id()));
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(&work)?;
    }
    #[cfg(not(target_os = "macos"))]
    fs::create_dir(&work)?;
    let next = work.join("next");
    let previous = work.join("previous");
    let result = (|| {
        stage(source, &next)?;
        check_package(&next)?;
        if exists {
            fs::rename(&installed, &previous)?;
        }
        if let Err(error) = fs::rename(&next, &installed) {
            if exists {
                fs::rename(&previous, &installed).map_err(|rollback| {
                    io::Error::other(format!(
                        "{error}. Could not restore the previous plugin from {}: {rollback}",
                        previous.display()
                    ))
                })?;
            }
            return Err(error);
        }
        if exists {
            fs::remove_dir_all(&previous)?;
        }
        Ok(())
    })();
    // Never delete a previous version left by a failed rollback.
    let _ = fs::remove_dir_all(&next);
    let _ = fs::remove_dir(&work);
    result
}

/// Handle the hidden installer before processing any other arguments, including data-folder overrides.
pub fn handle_command(args: &[String]) -> Option<Result<(), String>> {
    let argument = args.iter().find(|arg| matches!(arg.as_str(), INSTALL | REMOVE))?;
    if args.len() != 1 {
        return Some(Err("The plugin installer takes no other arguments.".into()));
    }
    let action = if argument == INSTALL {
        Action::Install
    } else {
        Action::Remove
    };
    Some(
        packaged_bundle()
            .and_then(|source| change(action, &source, destination().parent().unwrap()))
            .map_err(|error| error.to_string()),
    )
}

/// Run on a worker, after confirming the action and destination with the user.
pub fn run(action: Action) -> Result<String, String> {
    if action == Action::Install {
        packaged_bundle()
            .and_then(|source| check_package(&source))
            .map_err(|e| e.to_string())?;
    }
    if directory(destination(), false).map_err(|e| e.to_string())? {
        inspect_tree(destination(), destination()).map_err(|e| e.to_string())?;
    }
    let executable = std::env::current_exe().map_err(|e| e.to_string())?;
    elevate(&executable, if action == Action::Install { INSTALL } else { REMOVE }).map_err(|e| e.to_string())?;
    Ok("Restart DaVinci Resolve to load the change.".into())
}

#[cfg(target_os = "macos")]
fn elevate(executable: &Path, verb: &str) -> io::Result<()> {
    // The one shell boundary quotes both arguments. The helper invokes ditto and
    // xattr directly with argument vectors, never as interpolated shell text.
    let script = r#"on run argv
        do shell script (quoted form of (item 1 of argv) & " " & quoted form of (item 2 of argv)) with administrator privileges
    end run"#;
    let result = std::process::Command::new("/usr/bin/osascript")
        .args(["-e", script])
        .arg(executable)
        .arg(verb)
        .output()?;
    if !result.status.success() {
        return Err(io::Error::other(
            String::from_utf8_lossy(&result.stderr).trim().to_owned(),
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn elevate(executable: &Path, verb: &str) -> io::Result<()> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::ptr::null_mut;

    // SHELLEXECUTEINFOW on Windows x64, with the icon/monitor union represented
    // by its single pointer-sized slot.
    #[repr(C)]
    struct ShellExecuteInfo {
        size: u32,
        mask: u32,
        window: *mut c_void,
        verb: *const u16,
        file: *const u16,
        parameters: *const u16,
        directory: *const u16,
        show: i32,
        instance: *mut c_void,
        item_list: *mut c_void,
        class: *const u16,
        class_key: *mut c_void,
        hot_key: u32,
        icon: *mut c_void,
        process: *mut c_void,
    }
    const _: () = assert!(std::mem::size_of::<ShellExecuteInfo>() == 112);
    // Let rustc generate import thunks. Linking the system DLLs as ordinary
    // libraries produces out-of-range pseudo-relocations with gnullvm.
    #[link(name = "shell32.dll", kind = "raw-dylib", modifiers = "+verbatim")]
    extern "system" {
        fn ShellExecuteExW(info: *mut ShellExecuteInfo) -> i32;
    }
    #[link(name = "ole32.dll", kind = "raw-dylib", modifiers = "+verbatim")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, flags: u32) -> i32;
        fn CoUninitialize();
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn WaitForSingleObject(handle: *mut c_void, timeout: u32) -> u32;
        fn GetExitCodeProcess(handle: *mut c_void, code: *mut u32) -> i32;
    }

    let runas: Vec<u16> = "runas".encode_utf16().chain([0]).collect();
    let file: Vec<u16> = executable.as_os_str().encode_wide().chain([0]).collect();
    let params: Vec<u16> = verb.encode_utf16().chain([0]).collect();
    let mut info = ShellExecuteInfo {
        size: std::mem::size_of::<ShellExecuteInfo>() as u32,
        mask: 0x40 | 0x100 | 0x400, // NOCLOSEPROCESS, NOASYNC, FLAG_NO_UI
        verb: runas.as_ptr(),
        file: file.as_ptr(),
        parameters: params.as_ptr(),
        // SAFETY: All remaining fields accept zero or null, including SW_HIDE.
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: All UTF-16 strings are NUL-terminated and live throughout the call.
    // The worker balances successful apartment initialization on this same thread.
    let opened = unsafe {
        let initialized = CoInitializeEx(null_mut(), 0x6) >= 0;
        let launched = ShellExecuteExW(&mut info);
        let result = if launched == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        };
        if initialized {
            CoUninitialize();
        }
        result
    };
    opened?;
    if info.process.is_null() {
        return Err(io::Error::other("Could not start the plugin installer."));
    }
    // SAFETY: NOCLOSEPROCESS returns an owned process handle on successful launch.
    let process = unsafe { OwnedHandle::from_raw_handle(info.process) };
    let mut code = 0;
    // SAFETY: The handle stays open throughout both calls and code is writable.
    unsafe {
        if WaitForSingleObject(process.as_raw_handle(), u32::MAX) != 0
            || GetExitCodeProcess(process.as_raw_handle(), &mut code) == 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    if code != 0 {
        return Err(io::Error::other(
            "Plugin installation or removal failed. Close Resolve and try again.",
        ));
    }
    Ok(())
}

#[cfg(not(any(windows, target_os = "macos")))]
fn elevate(_: &Path, _: &str) -> io::Result<()> {
    Err(io::Error::other("The plugin installer supports Windows and macOS."))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> Self {
            use std::time::{SystemTime, UNIX_EPOCH};
            let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let mut parent = std::env::temp_dir().canonicalize().unwrap();
            // Some test sandboxes grant access to TEMP itself but deny metadata on
            // its ancestors. Keep the production path checks intact in that case.
            if directory(&parent, false).is_err() {
                parent = std::env::current_exe()
                    .unwrap()
                    .parent()
                    .unwrap()
                    .canonicalize()
                    .unwrap();
            }
            let root = parent.join(format!("doublefish-ofx-{}-{stamp}", std::process::id()));
            fs::create_dir(&root).unwrap();
            let fixture = Self(root.canonicalize().unwrap());
            for name in [BINARY, VERSION] {
                fs::create_dir_all(fixture.source().join(name).parent().unwrap()).unwrap();
            }
            fs::write(fixture.source().join(BINARY), b"plugin").unwrap();
            fs::write(fixture.source().join(VERSION), env!("CARGO_PKG_VERSION")).unwrap();
            fixture
        }

        fn source(&self) -> PathBuf {
            self.0.join("package").join(BUNDLE)
        }
        fn plugins(&self) -> PathBuf {
            self.0.join("OFX").join("Plugins")
        }
        fn installed(&self) -> PathBuf {
            self.plugins().join(BUNDLE)
        }
        fn apply(&self, action: Action) -> io::Result<()> {
            change(action, &self.source(), &self.plugins())
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn install_update_version_and_remove_leave_other_plugins_alone() {
        let test = Fixture::new();
        let other = test.plugins().join("Other.ofx.bundle");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("keep"), b"unrelated").unwrap();
        let current = env!("CARGO_PKG_VERSION");
        assert_eq!(status_at(&test.installed()), "Not installed");
        test.apply(Action::Install).unwrap();
        assert_eq!(status_at(&test.installed()), format!("Installed {current}"));
        assert_eq!(fs::read(test.installed().join(BINARY)).unwrap(), b"plugin");

        fs::write(test.source().join(VERSION), "1.2.3-test\r\n").unwrap();
        fs::write(test.source().join(BINARY), b"updated").unwrap();
        test.apply(Action::Install).unwrap();
        assert_eq!(
            status_at(&test.installed()),
            format!("Installed 1.2.3-test, this DoubleFish has {current}")
        );
        assert_eq!(fs::read(test.installed().join(BINARY)).unwrap(), b"updated");
        fs::remove_file(test.source().join(BINARY)).unwrap();
        assert!(test.apply(Action::Install).is_err());
        assert_eq!(fs::read(test.installed().join(BINARY)).unwrap(), b"updated");
        test.apply(Action::Remove).unwrap();
        assert_eq!(status_at(&test.installed()), "Not installed");
        assert_eq!(fs::read(other.join("keep")).unwrap(), b"unrelated");
        assert_eq!(fs::read_dir(test.plugins()).unwrap().count(), 1);
    }

    #[test]
    fn installer_verbs_reject_all_additional_arguments_before_any_file_access() {
        assert!(handle_command(&["--open".into(), "pattern.mp4".into()]).is_none());
        for verb in [INSTALL, REMOVE] {
            for args in [
                vec![verb.to_owned(), "other".into()],
                vec!["--data-folder".into(), "other".into(), verb.into()],
                vec![verb.into(), REMOVE.into()],
            ] {
                assert!(matches!(handle_command(&args), Some(Err(_))));
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn installed_bundle_does_not_inherit_download_write_permissions() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let test = Fixture::new();
        for name in [BINARY, VERSION] {
            fs::set_permissions(test.source().join(name), fs::Permissions::from_mode(0o666)).unwrap();
        }
        test.apply(Action::Install).unwrap();
        let parent = fs::metadata(test.plugins()).unwrap();
        for (name, mode) in [("", 0o755), ("Contents", 0o755), (BINARY, 0o755), (VERSION, 0o644)] {
            let installed = fs::metadata(test.installed().join(name)).unwrap();
            assert_eq!(installed.mode() & 0o7777, mode, "{name}");
            assert_eq!((installed.uid(), installed.gid()), (parent.uid(), parent.gid()));
        }
        assert_eq!(
            fs::metadata(test.source().join(VERSION)).unwrap().mode() & 0o7777,
            0o666
        );
    }

    #[test]
    fn unknown_contents_are_never_removed_or_copied() {
        let test = Fixture::new();
        let extra = test.source().join("other");
        fs::write(&extra, b"extra").unwrap();
        assert!(test.apply(Action::Install).is_err());
        assert!(!test.installed().exists());
        fs::remove_file(&extra).unwrap();
        test.apply(Action::Install).unwrap();
        let keep = test.installed().join("unrecognized");
        fs::write(&keep, b"keep").unwrap();
        assert!(test.apply(Action::Remove).is_err());
        assert!(test.apply(Action::Install).is_err());
        assert_eq!(fs::read(keep).unwrap(), b"keep");
    }

    #[cfg(windows)]
    #[test]
    fn windows_directory_junctions_and_file_links_are_both_rejected() {
        assert!(is_reparse_point(0x410));
        assert!(is_reparse_point(0x420));
        assert!(!is_reparse_point(0x10));
        assert!(!is_reparse_point(0x20));
    }

    #[test]
    fn reject_linked_bundle_and_linked_plugin_directory() {
        #[cfg(unix)]
        use std::os::unix::fs::symlink as symlink_dir;
        #[cfg(windows)]
        use std::os::windows::fs::symlink_dir;
        let test = Fixture::new();
        fs::create_dir_all(test.plugins()).unwrap();
        if let Err(error) = symlink_dir(test.source(), test.installed()) {
            if cfg!(windows) && error.raw_os_error() == Some(1314) {
                println!(
                    "reject_linked_bundle_and_linked_plugin_directory skipped: Windows denied symbolic link creation."
                );
                return;
            }
            panic!("{error}");
        }
        assert!(test.apply(Action::Install).is_err());
        assert!(test.apply(Action::Remove).is_err());
        let linked_parent = test.0.join("linked-parent");
        symlink_dir(test.0.join("package"), &linked_parent).unwrap();
        assert!(change(Action::Remove, &test.source(), &linked_parent).is_err());
        assert_eq!(fs::read(test.source().join(BINARY)).unwrap(), b"plugin");
    }
}
