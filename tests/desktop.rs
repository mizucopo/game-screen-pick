use std::{fs, path::Path, sync::atomic::AtomicBool};

use game_screen_pick::{extraction::extract, media::MediaTools};

#[test]
fn extracts_rotated_original_frames_without_overwriting() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().canonicalize().unwrap();
    let video = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/videos/03-multitrack-rotated.mov")
        .canonicalize()
        .unwrap();
    let output = root.join("抽出結果");
    let run = || {
        extract(
            &video,
            &output,
            0.51,
            Some(0.25),
            &MediaTools::default(),
            &AtomicBool::new(false),
        )
    };
    let record = run().unwrap();
    assert_eq!(record.source, "03-multitrack-rotated.mov");
    assert_eq!(record.stream_index, 0);
    assert_eq!(record.frames.len(), 3);
    for (frame, (file, seconds)) in
        record
            .frames
            .iter()
            .zip([("before.png", 0.5), ("frame.png", 0.75), ("after.png", 1.0)])
    {
        assert_eq!(frame.file, file);
        assert_eq!(frame.actual_seconds, seconds);
        assert_eq!((frame.width, frame.height), (96, 160));
        assert_eq!(
            image::image_dimensions(output.join(file)).unwrap(),
            (96, 160)
        );
    }
    let center = fs::read(output.join("frame.png")).unwrap();
    assert!(run().is_err());
    assert_eq!(fs::read(output.join("frame.png")).unwrap(), center);
}
