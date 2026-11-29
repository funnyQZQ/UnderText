use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    // macOS: sherpa-onnx dylibs sit next to the binary for `cargo run` (target/<profile>/)
    // and in Contents/Frameworks inside the .app bundle (see bundle.macOS.frameworks; tauri-build
    // adds the @executable_path/../Frameworks rpath itself).
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,@executable_path");
        llama_server_next_to_binary();
    }
    tauri_build::build()
}

/// Put llama-server and its libraries next to the binary in target/<profile>/, as the .app
/// has them in Contents/MacOS, so `cargo run` uses the same llama.cpp build as the release
/// (the app looks next to its own binary first). They come from third_party/llama.cpp,
/// which scripts/fetch_llama_server.sh fills. `cargo tauri build` runs this too, before it
/// bundles the files from third_party/llama.cpp (bundle.macOS.files).
fn llama_server_next_to_binary() {
    let src = Path::new("../../third_party/llama.cpp");
    println!("cargo:rerun-if-changed=../../third_party/llama.cpp/BUILD");
    println!("cargo:rerun-if-changed=../../scripts/fetch_llama_server.sh");
    if !src.join("BUILD").is_file() {
        let ok = Command::new("bash").arg("../../scripts/fetch_llama_server.sh").status().is_ok_and(|s| s.success());
        if !ok || !src.join("llama-server").is_file() {
            println!("cargo:warning=llama-server was not prepared (scripts/fetch_llama_server.sh failed); translation will look for Homebrew's llama.cpp instead");
            return;
        }
    }
    // OUT_DIR is target/<profile>/build/<crate>-<hash>/out
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let Some(dest) = out_dir.ancestors().nth(3) else { return };
    let Ok(entries) = std::fs::read_dir(src) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !(name == "llama-server" || (name.starts_with("lib") && name.ends_with(".dylib"))) {
            continue;
        }
        let to = dest.join(&*name);
        let same = std::fs::metadata(&to).ok().map(|m| m.len()) == entry.metadata().ok().map(|m| m.len());
        if !same {
            // fs::copy keeps the permissions (llama-server stays executable)
            if let Err(e) = std::fs::copy(entry.path(), &to) {
                println!("cargo:warning=could not copy {name} to {}: {e}", dest.display());
            }
        }
    }
}
