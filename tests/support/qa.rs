use std::path::Path;

/// Only the optional QA runner creates this directory in its private workspace.
pub fn directory() -> Option<&'static Path> {
    let directory = Path::new("synthetic-qa");
    (directory.is_dir()
        && std::env::current_dir().unwrap() != Path::new(env!("CARGO_MANIFEST_DIR")))
    .then_some(directory)
}
