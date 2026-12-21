use std::{env, fs};

pub fn embed() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows")
        || env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc")
    {
        return;
    }

    const MANIFEST: &str = "../../cmake/utf8.manifest";
    println!("cargo:rerun-if-changed={MANIFEST}");
    let path = fs::canonicalize(MANIFEST).expect("resolve UTF-8 application manifest");
    let path = path.to_str().expect("manifest path must be valid Unicode");
    // link.exe expects a regular drive or UNC path, without the verbatim prefix.
    let path = match path.strip_prefix(r"\\?\UNC\") {
        Some(share) => format!(r"\\{share}"),
        None => path.strip_prefix(r"\\?\").unwrap_or(path).to_owned(),
    };
    println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
    println!("cargo:rustc-link-arg-bins=/MANIFESTINPUT:{path}");
}
