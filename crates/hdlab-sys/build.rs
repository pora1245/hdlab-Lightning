#![deny(warnings)]
fn main() {
    println!("cargo:rerun-if-changed=../../include/hdlab_backend_abi.h");
    println!("cargo:rerun-if-changed=../../cuda/abi");
    println!("cargo:rerun-if-env-changed=HDLAB_BACKEND_LIB_DIR");
    println!("cargo:rustc-check-cfg=cfg(hdlab_native)");
    if let Some(path) = std::env::var_os("HDLAB_BACKEND_LIB_DIR") {
        println!("cargo:rustc-cfg=hdlab_native");
        println!("cargo:rustc-link-search=native={}", path.display());
        println!("cargo:rustc-link-lib=hdlab_backend");
    } else {
        let mut build = cc::Build::new();
        build.cpp(true);
        let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
        if windows && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
            for flag in [
                "/std:c++20",
                "/DNOMINMAX",
                "/DWIN32_LEAN_AND_MEAN",
                "/EHsc",
                "/utf-8",
                "/wd4100",
                "/wd4244",
            ] {
                build.flag(flag);
            }
        } else {
            build.std("c++20");
        }
        build
            .warnings_into_errors(true)
            .opt_level(2)
            .include("../../include")
            .include("../../cuda")
            .define("HDLAB_MOCK_DRIVER", None)
            .file("../../cuda/abi/abi_shim.cpp")
            .compile("hdlab_abi_mock");
    }
}
