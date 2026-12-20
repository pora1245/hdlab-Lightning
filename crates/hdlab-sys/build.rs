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
        cc::Build::new()
            .cpp(true)
            .std("c++20")
            .warnings_into_errors(true)
            .opt_level(2)
            .include("../../include")
            .define("HDLAB_MOCK_DRIVER", None)
            .file("../../cuda/abi/abi_shim.cpp")
            .compile("hdlab_abi_mock");
    }
}
