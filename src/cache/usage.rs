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
        let existing = match self.record_path(INDEX, &index, false)? {
            Some(path) => path.try_exists()?,
            None => false,
        };
        let mut usage = if existing {
            self.read::<Usage>(INDEX, &index)?
                .context("unrecognized cache usage index")?
        } else {
            Usage::default()
        };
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
        retire(&cache.root, &files)?;
        self.groups
            .retain(|group| !victims.contains(&group.workflow));
        Ok(remaining)
    }
}

/// Detach the entire verified set under the lock before unlinking anything.
/// If a move fails (e.g. a busy file on Windows), restore the earlier moves.
/// Never recursively delete a directory, even our private staging directory.
fn retire(root: &Path, files: &[(PathBuf, storage::FileIdentity)]) -> Result<()> {
    if files.is_empty() {
        return Ok(());
    }
    let staging = tempfile::Builder::new()
        .prefix(".retire-")
        .tempdir_in(root)?
        .keep();
    for (i, (path, identity)) in files.iter().enumerate() {
        let detach = || -> Result<()> {
            let source = storage::checked_path(path)?;
            ensure!(
                storage::file_identity(&source)? == *identity,
                "checkpoint replaced"
            );
            fs::rename(source, staging.join(i.to_string()))?;
            Ok(())
        };
        if let Err(error) = detach() {
            for (j, (original, _)) in files[..i].iter().enumerate().rev() {
                if storage::checked_path(original).is_ok()
                    && matches!(original.try_exists(), Ok(false))
                {
                    let _ = fs::rename(staging.join(j.to_string()), original);
                }
            }
            let _ = fs::remove_dir(&staging);
            return Err(error);
        }
    }
    for (i, (_, identity)) in files.iter().enumerate() {
        let path = storage::checked_path(&staging.join(i.to_string()))?;
        ensure!(
            storage::file_identity(&path)? == *identity,
            "staged checkpoint replaced"
        );
        fs::remove_file(path)?;
    }
    fs::remove_dir(staging)?;
    Ok(())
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
        assert!(retire(&cache.root, &files).is_err());
        hit(&mut cache, "probe", "first");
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
