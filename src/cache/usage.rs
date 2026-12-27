//! Desktop retention is scoped to one locked Cache. The workflow key already
//! describes the inputs and analysis, independently of output path and limit.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use super::{Cache, MAX_RECORD_BYTES, decode, key, valid_digest};
use crate::storage;

const KINDS: &[&str] = &[
    "probe",
    "contexts",
    "semantic",
    "semantic-plans",
    "assessments",
];
const INDEX: &str = "usage-v1";

#[derive(Default)]
pub(super) struct Activity {
    cache_only: bool,
    used: BTreeMap<String, String>,
    written: BTreeSet<String>,
    changed: bool,
}

impl Activity {
    pub(super) fn record(&mut self, kind: &str, key: &str, bytes: &[u8], written: bool) {
        self.changed |= written;
        // The common input identity index is counted but never evicted.
        if KINDS.contains(&kind) {
            let id = format!("{kind}/{key}");
            self.used.insert(id.clone(), storage::sha256(bytes));
            if written {
                self.written.insert(id);
            }
        }
    }
}

#[derive(Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Usage {
    // Oldest first. A logical order also works with coarse filesystem clocks.
    groups: Vec<Group>,
    // A different run can regenerate only part of a retired workflow.
    // Remember all batch keys, without pinning the checkpoints themselves.
    retired_assessments: BTreeMap<String, BTreeSet<String>>,
    bytes: Option<u64>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Group {
    workflow: String,
    complete: bool,
    // Only validated checkpoint addresses and the digest of their exact bytes.
    records: BTreeMap<String, String>,
}

impl Cache {
    fn read_usage(&mut self) -> Result<Usage> {
        let index = key(&INDEX)?;
        if let Some(path) = self.record_path(INDEX, &index, false)?
            && path.try_exists()?
        {
            return self
                .read::<Usage>(INDEX, &index)?
                .context("unrecognized cache usage index");
        }
        Ok(Usage::default())
    }

    // Completed output takes precedence, including when the cache was lost.
    // Legacy runs have no manifest, so keep the normal validated lookup path.
    pub(crate) fn check_cached_assessments(&mut self, workflow: &str) -> Result<()> {
        if !self
            .usage
            .as_ref()
            .is_some_and(|activity| activity.cache_only)
        {
            return Ok(());
        }
        let usage = self.read_usage()?;
        let known = usage
            .groups
            .iter()
            .filter(|group| group.workflow == workflow)
            .flat_map(|group| group.records.keys())
            .filter_map(|id| id.strip_prefix("assessments/"));
        let retired = usage
            .retired_assessments
            .get(workflow)
            .into_iter()
            .flatten()
            .map(String::as_str);
        for id in known.chain(retired) {
            ensure!(
                self.record_path("assessments", id, false)?
                    .is_some_and(|path| path.is_file()),
                "cache-only: required assessment checkpoint is missing"
            );
        }
        Ok(())
    }

    pub(crate) fn track_usage(&mut self, cache_only: bool) {
        self.usage = Some(Activity {
            cache_only,
            ..Activity::default()
        });
    }

    pub(crate) fn require_analysis_allowed(&self) -> Result<()> {
        ensure!(
            !self
                .usage
                .as_ref()
                .is_some_and(|activity| activity.cache_only),
            "cache-only: required media checkpoint is missing"
        );
        Ok(())
    }

    /// Run before releasing the namespace lock, including on ordinary cancellation.
    /// Maintenance errors never discard a successfully published selection.
    pub(crate) fn finish_usage(
        &mut self,
        workflow: &str,
        limit: u64,
        completed: bool,
    ) -> Option<String> {
        let activity = self.usage.take()?;
        if !completed && activity.written.is_empty() {
            // A failed lookup alone creates no resumable work. Keep existing
            // completion and interruption records unchanged.
            return None;
        }
        match self.update_usage(workflow, activity, limit, completed) {
            Ok(true) => Some("今回使用したキャッシュや再開用など、保護中のキャッシュだけで容量上限を超えています。".into()),
            Ok(false) => None,
            Err(_) => Some("キャッシュの整理を完了できませんでした。キャッシュフォルダと空き容量を確認してください。".into()),
        }
    }

    fn update_usage(
        &mut self,
        workflow: &str,
        activity: Activity,
        limit: u64,
        completed: bool,
    ) -> Result<bool> {
        let index = key(&INDEX)?;
        let mut usage = self.read_usage()?;
        let unchanged = !activity.changed;
        usage.observe(workflow, activity, completed);
        if !completed {
            // Persist resume protection even if an unrelated directory cannot
            // be inspected. Force a fresh measurement on the next success.
            usage.bytes = None;
            self.write(INDEX, &index, &usage)?;
            return Ok(false);
        }
        // Ordinary completed-output hits need no directory walk or payload reads.
        let bytes = match usage.bytes {
            Some(bytes) if unchanged && bytes <= limit => bytes,
            _ => self.checkpoint_bytes()?,
        };
        usage.bytes = Some(bytes);
        self.write(INDEX, &index, &usage)?;
        if bytes <= limit {
            return Ok(false);
        }
        let group_count = usage.groups.len();
        let remaining = usage.evict(self, workflow, bytes, limit)?;
        if usage.groups.len() < group_count {
            usage.bytes = Some(remaining);
            self.write(INDEX, &index, &usage)?;
        }
        Ok(remaining > limit)
    }

    fn checkpoint_bytes(&self) -> Result<u64> {
        let mut total = 0_u64;
        for kind in KINDS.iter().copied().chain(["inputs"]) {
            let dir = storage::checked_path(&self.root.join(kind))?;
            if !dir.try_exists()? {
                continue;
            }
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                if entry
                    .file_name()
                    .to_str()
                    .and_then(|name| name.strip_suffix(".json"))
                    .is_some_and(valid_digest)
                {
                    let meta = fs::symlink_metadata(entry.path())?;
                    if meta.is_file() && !storage::is_link(&meta) {
                        total = total.saturating_add(meta.len());
                    }
                }
            }
        }
        Ok(total)
    }
}

impl Usage {
    fn observe(&mut self, workflow: &str, activity: Activity, mut complete: bool) {
        let skipped_analysis = activity.used.is_empty();
        if complete && !skipped_analysis {
            self.retired_assessments.remove(workflow);
        }
        let mut records = BTreeMap::new();
        // Hits can share a checkpoint with an older or interrupted run. A legacy
        // file with no ownership history might still belong to a paused run.
        for (id, digest) in activity.used {
            if activity.written.contains(&id)
                || self
                    .groups
                    .iter()
                    .any(|g| g.records.get(&id) == Some(&digest))
            {
                records.insert(id, digest);
            }
        }
        if let Some(pos) = self.groups.iter().position(|g| g.workflow == workflow) {
            // A warm output skips all downstream lookups; a semantic plan hit
            // also skips its individual chunks. Preserve their membership.
            let mut previous = self.groups.remove(pos);
            // An output hit elsewhere is not a resume of unfinished analysis.
            if skipped_analysis {
                complete = previous.complete;
            }
            previous.records.append(&mut records);
            records = previous.records;
        }
        if !records.is_empty() {
            self.groups.push(Group {
                workflow: workflow.into(),
                complete,
                records,
            });
        }
    }

    fn evict(
        &mut self,
        cache: &Cache,
        current: &str,
        mut remaining: u64,
        limit: u64,
    ) -> Result<u64> {
        let mut references = BTreeMap::new();
        for group in &self.groups {
            for id in group.records.keys() {
                *references.entry(id).or_insert(0_usize) += 1;
            }
        }
        let mut victims = BTreeSet::new();
        let mut files = Vec::new();
        for group in &self.groups {
            if !group.complete || group.workflow == current {
                continue;
            }
            victims.insert(group.workflow.clone());
            for (id, digest) in &group.records {
                let count = references.get_mut(id).expect("counted above");
                *count -= 1;
                if *count != 0 {
                    continue;
                }
                let (kind, key) = id
                    .split_once('/')
                    .context("invalid checkpoint identifier")?;
                ensure!(KINDS.contains(&kind), "unknown checkpoint kind");
                let Some(path) = cache.record_path(kind, key, false)? else {
                    continue;
                };
                if !path.try_exists()? {
                    continue;
                }
                let identity = storage::file_identity(&path)?;
                let bytes = storage::read_regular(&path, MAX_RECORD_BYTES)?;
                ensure!(
                    storage::sha256(&bytes) == *digest
                        && decode::<serde_json::Value>(&bytes, kind, key).is_some(),
                    "checkpoint no longer belongs to this group"
                );
                remaining = remaining.saturating_sub(bytes.len() as u64);
                files.push((path, identity));
            }
            if remaining <= limit {
                break;
            }
        }
        retire(&cache.root, &files, |path| fs::remove_file(path))?;
        self.groups.retain(|group| {
            if !victims.contains(&group.workflow) {
                return true;
            }
            // Include shared batches too: their remaining owner may be
            // retired on a later run while this workflow is still absent.
            let batches: BTreeSet<_> = group
                .records
                .keys()
                .filter_map(|id| id.strip_prefix("assessments/").map(str::to_owned))
                .collect();
            if !batches.is_empty() {
                self.retired_assessments
                    .insert(group.workflow.clone(), batches);
            }
            false
        });
        Ok(remaining)
    }
}

/// Detach the entire verified set under the lock before unlinking anything.
/// If a move fails (e.g. a busy file on Windows), restore the earlier moves.
/// Never recursively delete a directory, even our private staging directory.
fn retire(
    root: &Path,
    files: &[(PathBuf, storage::FileIdentity)],
    mut unlink: impl FnMut(&Path) -> std::io::Result<()>,
) -> Result<()> {
    if files.is_empty() {
        return Ok(());
    }
    let staging = tempfile::Builder::new()
        .prefix(".retire-")
        .tempdir_in(root)?
        .keep();
    let result = (|| -> Result<()> {
        for (i, (path, identity)) in files.iter().enumerate() {
            let source = storage::checked_path(path)?;
            ensure!(
                storage::file_identity(&source)? == *identity,
                "checkpoint replaced"
            );
            fs::rename(source, staging.join(i.to_string()))?;
        }
        for (i, (_, identity)) in files.iter().enumerate() {
            let path = storage::checked_path(&staging.join(i.to_string()))?;
            ensure!(
                storage::file_identity(&path)? == *identity,
                "staged checkpoint replaced"
            );
            unlink(&path)?;
        }
        Ok(())
    })();
    if result.is_err() {
        // Restore every still-owned file, including those after a failed
        // unlink. The persisted manifest remains valid for a later retry.
        for (i, (original, identity)) in files.iter().enumerate().rev() {
            if let Ok(path) = storage::checked_path(&staging.join(i.to_string()))
                && storage::file_identity(&path).is_ok_and(|id| id == *identity)
                && storage::checked_path(original).is_ok()
                && matches!(original.try_exists(), Ok(false))
            {
                let _ = fs::rename(path, original);
            }
        }
    }
    fs::remove_dir(staging)?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_retirement_restores_already_moved_checkpoints() {
        let root = tempfile::tempdir().unwrap();
        let mut cache = open(root.path());
        let a = write(&mut cache, "probe", "first");
        let b = write(&mut cache, "semantic", "second");
        let files = [a, b.clone()].map(|p| (p.clone(), storage::file_identity(&p).unwrap()));
        fs::remove_file(&b).unwrap();
        assert!(retire(&cache.root, &files, |_| panic!("must not unlink")).is_err());
        hit(&mut cache, "probe", "first");
    }

    #[test]
    fn failed_unlink_restores_every_remaining_record_for_retry() {
        let root = tempfile::tempdir().unwrap();
        let mut cache = open(root.path());
        let files = ["one", "two", "three"].map(|name| {
            let path = write(&mut cache, "assessments", name);
            let identity = storage::file_identity(&path).unwrap();
            (path, identity)
        });
        assert_eq!(finish(cache, "a", u64::MAX, true), None);
        let mut cache = open(root.path());
        let mut attempts = 0;
        let result = retire(&cache.root, &files, |path| {
            attempts += 1;
            if attempts == 2 {
                return Err(std::io::ErrorKind::PermissionDenied.into());
            }
            fs::remove_file(path)
        });
        assert!(result.is_err());
        assert!(!files[0].0.exists());
        hit(&mut cache, "assessments", "two");
        hit(&mut cache, "assessments", "three");
        drop(cache);
        assert_eq!(finish(open(root.path()), "b", 1, true), None);
        assert!(files.iter().all(|(path, _)| !path.exists()));
    }

    #[test]
    fn cache_only_detects_an_evicted_batch_before_media_and_does_not_pin_shared_hits() {
        let root = tempfile::tempdir().unwrap();
        let mut a = open(root.path());
        let probe = write(&mut a, "probe", "shared");
        let batch = write(&mut a, "assessments", "first");
        assert_eq!(finish(a, "a", u64::MAX, true), None);
        let mut b = open(root.path());
        hit(&mut b, "probe", "shared");
        write(&mut b, "assessments", "second");
        let limit = b.checkpoint_bytes().unwrap() - 1;
        assert_eq!(finish(b, "b", limit, true), None);
        assert!(!batch.exists() && probe.exists());

        let mut cache = open(root.path());
        cache.track_usage(true);
        assert!(cache.check_cached_assessments(&key(&"a").unwrap()).is_err());
        cache.check_cached_assessments(&key(&"b").unwrap()).unwrap();
        hit(&mut cache, "probe", "shared");
        assert_eq!(finish(cache, "miss", 1, false), None);
        assert_eq!(finish(open(root.path()), "next", 1, true), None);
        assert!(!probe.exists());
    }

    #[test]
    fn cache_only_requires_every_batch_after_partial_regeneration() {
        let root = tempfile::tempdir().unwrap();
        let mut a = open(root.path());
        let batches = ["primary", "secondary"];
        for name in batches {
            write(&mut a, "assessments", name);
        }
        assert_eq!(finish(a, "a", u64::MAX, true), None);
        assert_eq!(finish(open(root.path()), "other", 1, true), None);
        let workflow = key(&"a").unwrap();
        for name in batches {
            let mut b = open(root.path());
            let batch = write(&mut b, "assessments", name);
            assert_eq!(finish(b, name, u64::MAX, true), None);
            let mut check = open(root.path());
            check.track_usage(true);
            assert!(check.check_cached_assessments(&workflow).is_err());
            fs::remove_file(batch).unwrap();
        }
        let mut b = open(root.path());
        for name in batches {
            write(&mut b, "assessments", name);
        }
        assert_eq!(finish(b, "complete", u64::MAX, true), None);
        let mut check = open(root.path());
        check.track_usage(true);
        check.check_cached_assessments(&workflow).unwrap();
    }

    fn open(root: &Path) -> Cache {
        let mut cache = Cache::open(&root.canonicalize().unwrap()).unwrap();
        cache.track_usage(false);
        cache
    }

    fn write(cache: &mut Cache, kind: &str, name: &str) -> PathBuf {
        let id = key(&name).unwrap();
        cache.write(kind, &id, &name).unwrap();
        cache.record_path(kind, &id, false).unwrap().unwrap()
    }

    fn hit(cache: &mut Cache, kind: &str, name: &str) {
        let id = key(&name).unwrap();
        assert_eq!(
            cache.read::<String>(kind, &id).unwrap().as_deref(),
            Some(name)
        );
    }

    fn finish(mut cache: Cache, workflow: &str, limit: u64, complete: bool) -> Option<String> {
        cache.finish_usage(&key(&workflow).unwrap(), limit, complete)
    }

    #[test]
    fn warm_output_refreshes_entire_group_and_shared_hits_survive_lru_eviction() {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path();
        let mut a = open(parent);
        let probe = write(&mut a, "probe", "probe");
        let a_plan = write(&mut a, "semantic-plans", "a");
        let a_chunk = write(&mut a, "semantic", "a");
        assert_eq!(finish(a, "a", u64::MAX, true), None);

        let mut b = open(parent);
        hit(&mut b, "probe", "probe");
        let b_context = write(&mut b, "contexts", "b");
        let b_batch = write(&mut b, "assessments", "b");
        assert_eq!(finish(b, "b", u64::MAX, true), None);
        // Direct reuse of completed output skips even the plan and probe.
        assert_eq!(finish(open(parent), "a", u64::MAX, true), None);

        let mut c = open(parent);
        hit(&mut c, "probe", "probe");
        let c_batch = write(&mut c, "assessments", "c");
        let limit = c.checkpoint_bytes().unwrap() - 1;
        assert!(b_context.exists() && b_batch.exists());
        assert!(Cache::open(&parent.canonicalize().unwrap()).is_err());
        assert_eq!(finish(c, "c", limit, true), None);
        assert!(!b_context.exists() && !b_batch.exists());
        assert!(a_plan.exists() && a_chunk.exists() && c_batch.exists());
        assert!(probe.exists());
    }

    #[test]
    fn interrupted_work_keeps_both_new_records_and_borrowed_hits_until_resume() {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path();
        let mut a = open(parent);
        let shared = write(&mut a, "contexts", "shared");
        let old = write(&mut a, "assessments", "old");
        assert_eq!(finish(a, "old", u64::MAX, true), None);
        let mut interrupted = open(parent);
        hit(&mut interrupted, "contexts", "shared");
        let partial = write(&mut interrupted, "semantic", "first");
        assert_eq!(finish(interrupted, "resume", 1, false), None);
        assert!(old.exists());

        // An existing output in a different destination can return early
        // without completing this interrupted run's remaining checkpoints.
        assert_eq!(finish(open(parent), "resume", u64::MAX, true), None);
        let mut b = open(parent);
        let recent = write(&mut b, "probe", "b");
        assert!(finish(b, "b", 1, true).unwrap().contains("保護中"));
        assert!(!old.exists());
        assert!(shared.exists() && partial.exists() && recent.exists());

        let mut resumed = open(parent);
        hit(&mut resumed, "contexts", "shared");
        hit(&mut resumed, "semantic", "first");
        let last = write(&mut resumed, "semantic", "last");
        assert!(
            finish(resumed, "resume", 1, true)
                .unwrap()
                .contains("保護中")
        );
        assert!(!recent.exists());
        assert!(shared.exists() && partial.exists() && last.exists());

        assert_eq!(finish(open(parent), "other", 1, true), None);
        assert!(!shared.exists() && !partial.exists() && !last.exists());
    }

    #[test]
    fn cleanup_does_not_follow_a_replaced_checkpoint_directory() {
        let root = tempfile::tempdir().unwrap();
        let mut cache = open(root.path());
        let record = write(&mut cache, "probe", "a");
        let directory = record.parent().unwrap();
        let outside = root.path().join("outside");
        assert_eq!(finish(cache, "a", u64::MAX, true), None);
        fs::rename(directory, &outside).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, directory).unwrap();
        #[cfg(windows)]
        std::os::windows::fs::symlink_dir(&outside, directory).unwrap();
        let mut b = open(root.path());
        write(&mut b, "assessments", "b");
        assert!(finish(b, "b", 1, true).is_some());
        assert!(outside.join(record.file_name().unwrap()).exists());
    }

    #[test]
    fn legacy_checkpoints_input_index_and_unrelated_files_stay_in_place() {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().canonicalize().unwrap();
        let mut legacy = Cache::open(&parent).unwrap();
        let legacy_file = write(&mut legacy, "probe", "legacy");
        let unknown = legacy.root.join("probe").join("holiday.jpg");
        fs::write(&unknown, b"family").unwrap();
        let unrelated = write(&mut legacy, "future-kind", "unknown");
        drop(legacy);

        let mut current = open(&parent);
        hit(&mut current, "probe", "legacy");
        let inputs = write(&mut current, "inputs", "identities");
        let batch = write(&mut current, "assessments", "new");
        assert_eq!(finish(current, "a", u64::MAX, true), None);
        let other = tempfile::tempdir().unwrap();
        assert_eq!(finish(open(other.path()), "b", 1, true), None);
        assert!(batch.exists());
        assert!(
            finish(open(&parent), "b", 1, true)
                .unwrap()
                .contains("保護中")
        );
        assert!(!batch.exists());
        assert!(legacy_file.exists() && inputs.exists() && unrelated.exists());
        assert_eq!(fs::read(unknown).unwrap(), b"family");
    }

    #[test]
    fn replacement_or_invalid_usage_index_blocks_deletion_without_overwriting_unknown_data() {
        let root = tempfile::tempdir().unwrap();
        let mut a = open(root.path());
        let first = write(&mut a, "assessments", "a");
        let replaced = write(&mut a, "probe", "a");
        assert_eq!(finish(a, "a", u64::MAX, true), None);
        fs::write(&replaced, b"edited").unwrap();
        let warning = finish(open(root.path()), "b", 1, true).unwrap();
        assert!(warning.contains("整理を完了できません"));
        assert!(first.exists());
        assert_eq!(fs::read(&replaced).unwrap(), b"edited");
        let b = open(root.path());
        let index = b
            .record_path(INDEX, &key(&INDEX).unwrap(), false)
            .unwrap()
            .unwrap();
        fs::write(&index, b"unrecognized").unwrap();
        assert!(finish(b, "b", 1, true).is_some());
        assert_eq!(fs::read(index).unwrap(), b"unrecognized");
        assert!(first.exists() && replaced.exists());
    }
}
