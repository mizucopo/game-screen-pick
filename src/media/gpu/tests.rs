use super::*;

#[test]
#[ignore = "manual comparison against a local recording on the target hardware"]
fn compare_extraction() -> Result<()> {
    let source = std::io::stdin()
        .lines()
        .next()
        .context("provide a video path on stdin")??;
    let source = PathBuf::from(source);
    let tools = MediaTools::default();
    let cancelled = AtomicBool::new(false);
    let probe = detect(&tools, &cancelled)?;
    println!("available={} {}", probe.available, probe.reason);
    let video = tools.probe(&source, &cancelled)?;
    let requests = (0..BATCH)
        .map(|i| video.duration_seconds * i as f64 / (BATCH - 1) as f64)
        .collect::<Vec<_>>();
    for round in 0..3 {
        let mut reference = None;
        for gpu in [round % 2 == 1, round % 2 == 0] {
            let mut decoder = CandidateDecoder {
                enabled: gpu,
                ..Default::default()
            };
            let start = Instant::now();
            let mut images = if gpu {
                decoder.prefetch(&tools, &video, &requests, &cancelled)?
            } else {
                vec![]
            };
            for &s in &requests[images.len()..] {
                images.push(tools.extract(&video, s, &cancelled)?);
            }
            println!(
                "round={} gpu={} elapsed={:.3} {}",
                round + 1,
                gpu,
                start.elapsed().as_secs_f64(),
                decoder.status()
            );
            let evidence = images
                .iter()
                .map(|frame| {
                    Ok((
                        frame.requested_seconds,
                        frame.actual_seconds,
                        frame.width,
                        frame.height,
                        crate::storage::sha256(&fs::read(frame.path())?),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            assert_eq!(reference.get_or_insert_with(|| evidence.clone()), &evidence);
        }
    }
    Ok(())
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/videos/01-blocks.mkv")
}

#[test]
fn probe_exercises_real_png_encoding_even_without_a_device() -> Result<()> {
    let tools = MediaTools::default();
    assert!(
        detect(&tools, &AtomicBool::new(true))
            .err()
            .unwrap()
            .is::<Interrupted>()
    );
    let status = detect(&tools, &AtomicBool::new(false))?;
    assert!(!status.reason.is_empty());
    let video = tools.probe(&fixture(), &AtomicBool::new(false))?;
    assert!(!supported(&tools, &video, &AtomicBool::new(false))?);
    Ok(())
}

#[test]
fn rejects_a_partial_batch_or_wrong_pts_digest_and_display_size() -> Result<()> {
    let tools = MediaTools::default();
    let cancelled = AtomicBool::new(false);
    let mut video = tools.probe(&fixture(), &cancelled)?;
    let png = fs::read(tools.extract(&video, 0., &cancelled)?.path())?;
    video.start_seconds = 1.25;
    let frames = [&video.frames[0], &video.frames[1]];
    let manifest = format!(
        "#tb 0: 1/1000000\n0,0,1250000,0,{0},{1}\n0,0,1500000,0,{0},{1}\n",
        png.len(),
        crate::storage::sha256(&png)
    );
    let mut images = png.repeat(2);
    let check = |images: &[u8], manifest: &str| {
        verify(&video, &frames, images, manifest.as_bytes(), &cancelled)
    };
    assert_eq!(check(&images, &manifest)?.len(), 2);
    assert!(check(&png, &manifest).is_err());
    assert!(check(&images, &manifest.replace("1500000", "1499999")).is_err());
    images[png.len() + 40] ^= 1;
    assert!(check(&images, &manifest).is_err());
    images[png.len() + 40] ^= 1;
    video.width += 1;
    assert!(verify(&video, &frames, &images, manifest.as_bytes(), &cancelled).is_err());
    Ok(())
}

#[cfg(unix)]
fn wrapper(path: &Path, script: &str) -> Result<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    fs::write(path, format!("#!/bin/sh\nset -eu\n{script}\n"))?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    Ok(path.to_owned())
}

// Simulate the two hardware invocations by replaying actual PNG packets.
// Keep CPU extraction real, including its private workspaces and cleanup.
#[cfg(unix)]
#[test]
fn reordered_requests_and_mid_batch_failure_keep_the_cpu_contract() -> Result<()> {
    let cancelled = AtomicBool::new(false);
    let mut tools = MediaTools::default();
    let video = tools.probe(&fixture(), &cancelled)?;
    let root = tempfile::tempdir()?;
    let path = root.path();
    let requests = [1.2, 0., 0.25, 6., 3., 0.5, 4., 2., 1., 5., 1.75, 3.6];
    let reference = requests
        .iter()
        .map(|&s| tools.extract(&video, s, &cancelled))
        .collect::<Result<Vec<_>>>()?;
    for (name, range) in [("sample", 0..3), ("batch", 3..12)] {
        let mut sorted = reference[range].iter().collect::<Vec<_>>();
        sorted.sort_by(|a, b| a.actual_seconds.total_cmp(&b.actual_seconds));
        let mut data = vec![];
        let mut manifest = String::from("#tb 0: 1/1000000\n");
        for frame in sorted {
            let bytes = fs::read(frame.path())?;
            manifest += &format!(
                "0,0,{:.0},0,{},{}\n",
                frame.actual_seconds * 1e6,
                bytes.len(),
                crate::storage::sha256(&bytes)
            );
            data.extend(bytes);
        }
        fs::write(path.join(name), data)?;
        fs::write(path.join(format!("{name}.hash")), manifest)?;
    }
    tools.ffprobe = wrapper(
        &path.join("probe"),
        r#"echo '{"streams":[{"codec_name":"h264","pix_fmt":"yuv420p","field_order":"progressive"}]}'"#,
    )?;
    tools.ffmpeg = wrapper(
        &path.join("decode"),
        r#"
case " $* " in
  *" -hwaccel "*) ;;
  *) exec ffmpeg "$@" ;;
esac
cd "$(dirname "$0")"
case " $* " in
  *" -frames:v 3 "*) file=sample ;;
  *) file=batch ;;
esac
cat "$file.hash" >&2
cat "$file"
"#,
    )?;
    let check_prefetch = |gpu_ms, expected_count, reason: &str| -> Result<()> {
        let mut decoder = CandidateDecoder {
            enabled: true,
            ..Default::default()
        };
        // The CPU sample also sets the timeout for the real replay processes.
        let frames = decoder.prefetch_with_timing(
            &tools,
            &video,
            &requests,
            &cancelled,
            |_| Duration::from_secs(10),
            |_| Duration::from_millis(gpu_ms),
        )?;
        assert_eq!(frames.len(), expected_count, "{}", decoder.status());
        assert!(decoder.status().contains(reason), "{}", decoder.status());
        for (frame, cpu) in frames.into_iter().zip(&reference) {
            assert_eq!(frame.requested_seconds, cpu.requested_seconds);
            assert_eq!(frame.actual_seconds, cpu.actual_seconds);
            let file = frame.path();
            assert_eq!(fs::read(&file)?, fs::read(cpu.path())?);
            drop(frame);
            assert!(!file.exists());
        }
        Ok(())
    };

    // A valid batch is accepted just below 85%, but not at the boundary.
    check_prefetch(8_499, requests.len(), "CPU（比較用の候補）")?;
    check_prefetch(8_500, 3, "GPU の速度優位を確認できず")?;

    // Fail on the last PNG so the already verified packets must be discarded.
    let batch = path.join("batch");
    let bytes = fs::read(&batch)?;
    fs::write(batch, &bytes[..bytes.len() - 1])?;
    check_prefetch(8_499, 3, "一括抽出に失敗")
}

#[cfg(unix)]
#[test]
fn a_stalled_driver_times_out_but_cancellation_stays_an_interruption() -> Result<()> {
    let cancelled = AtomicBool::new(false);
    let tools = MediaTools::default();
    let video = tools.probe(&fixture(), &cancelled)?;
    let root = tempfile::tempdir()?;
    let tools = MediaTools {
        ffmpeg: wrapper(&root.path().join("stalled"), "sleep 30")?,
        ..tools
    };
    let attempt = || {
        batch(
            &tools,
            &video,
            &[0.],
            NVDEC,
            &cancelled,
            Duration::from_millis(100),
        )
    };
    assert!(attempt().unwrap_err().is::<TimedOut>());
    cancelled.store(true, Ordering::Relaxed);
    assert!(attempt().unwrap_err().is::<Interrupted>());
    let mut decoder = CandidateDecoder::default();
    assert!(
        decoder
            .prefetch(&tools, &video, &[0.; BATCH], &cancelled)
            .unwrap_err()
            .is::<Interrupted>()
    );
    Ok(())
}
