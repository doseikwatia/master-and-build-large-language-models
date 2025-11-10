fn main() {
    // Ignore user-provided LibTorch environment variables
    for var in ["LIBTORCH", "LIBTORCH_INCLUDE", "LIBTORCH_LIB"] {
        unsafe { std::env::remove_var(var) };
    }

    // Force auto-download of the correct LibTorch version (2.6.0)
    println!("cargo:rustc-env=TORCH_USE_MPS=1");

    // Optional: make sure build re-runs if user changes these vars
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-env-changed=LIBTORCH_INCLUDE");
    println!("cargo:rerun-if-env-changed=LIBTORCH_LIB");
}
