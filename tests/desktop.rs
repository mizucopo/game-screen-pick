use std::{fs, path::Path, sync::atomic::AtomicBool};

use game_screen_pick::desktop::ExtractRequest;
use serde_json::json;

#[test]
fn extracts_and_previews_original_frames_without_overwriting() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().canonicalize().unwrap();
    let video = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/videos/03-multitrack-rotated.mov")
        .canonicalize()
        .unwrap();
    let output = root.join("抽出結果");
    let request = || {
        serde_json::from_value::<ExtractRequest>(json!({
            "input_video": video,
            "output_directory": output,
            "at": 0.51,
            "context_seconds": 0.25,
        }))
        .unwrap()
    };
    let cancelled = AtomicBool::new(false);
    let result = request().run(&cancelled, &|_| {}).unwrap();
    let data = serde_json::to_value(&result).unwrap();
    assert_eq!(data["frames"][1]["seconds"], 0.75);
    assert_eq!(data["frames"][1]["file"], "frame.png");
    assert!(!data["frames"][1]["reason"].as_str().unwrap().is_empty());
    assert!(
        result
            .preview("frame.png", 100)
            .unwrap()
            .starts_with("data:image/jpeg;base64,")
    );
    let center = fs::read(output.join("frame.png")).unwrap();
    assert!(request().run(&cancelled, &|_| {}).is_err());
    assert_eq!(fs::read(output.join("frame.png")).unwrap(), center);
}
