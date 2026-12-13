use std::env;

fn main() {
    // The native packaging hook creates the build evidence after debug checks.
    // Never remove these required resources from a release build.
    if env::var("PROFILE").as_deref() == Ok("debug") {
        let mut config: serde_json::Value = env::var("TAURI_CONFIG")
            .map(|config| serde_json::from_str(&config).expect("invalid TAURI_CONFIG"))
            .unwrap_or_default();
        let template: serde_json::Value =
            serde_json::from_str(include_str!("tauri.conf.json")).expect("invalid Tauri config");
        for path in template["bundle"]["resources"].as_object().unwrap().keys() {
            if path.starts_with("../target/tauri-evidence/") {
                config["bundle"]["resources"][path] = serde_json::Value::Null;
            }
        }
        // SAFETY: this build script is single-threaded before tauri_build starts.
        unsafe { env::set_var("TAURI_CONFIG", config.to_string()) };
    }
    tauri_build::build()
}
