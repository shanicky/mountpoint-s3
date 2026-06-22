//! Read-only Redis metadata source used to short-circuit S3 `HeadObject` + `ListObjectsV2`
//! during `lookup`/`readdir`.
//!
//! Mountpoint only ever READS from Redis here; it never writes or backfills. The data is
//! expected to be populated by an external process when checkpoints are synced. Any miss,
//! timeout, parse error, or connection failure returns `None` so the caller transparently falls
//! back to S3; Redis is never on the critical path for correctness.
//!
//! # Schema contract (must match the external writer)
//!
//! One Redis HASH per directory:
//! - KEY   = `<bucket>/<dir-full-key>`, where `<dir-full-key>` includes the mount prefix and always
//!           ends with `/` (exactly what `full_key_for_inode` produces).
//! - FIELD = `child/<immediate-child-name>` for an entry, or `complete` for the directory
//!           completeness marker.
//! - VALUE = `F|<size>|<etag>` for a regular file, `D` for a subdirectory, or `<child_count>` for
//!           `complete`.
//!
//! `lookup`  = `HGET <dir-key> child/<child-name>` + `HLEN <dir-key>` + `HGET <dir-key> complete`
//! `readdir` = `HLEN <dir-key>` + `HGET <dir-key> complete` + `HGETALL <dir-key>`
//!
//! The `complete` count must match `HLEN - 1`; otherwise the directory is treated as incomplete and
//! mountpoint falls back to S3.
//!
//! ## etag must be correct
//!
//! Mountpoint pins every data GET with `if_match` using the stored etag, so the value MUST be the
//! object's real etag. A wrong etag makes reads fail with `ESTALE` ("stale file handle"); the 412
//! precondition is NOT retried or fallen back to S3, it fails the read. Store the etag verbatim as
//! S3 returns it, INCLUDING the surrounding double quotes (e.g.
//! `"d41d8cd98f00b204e9800998ecf8427e-3"`), so it is byte-identical to what mountpoint's native S3
//! path would hold. (AWS S3 also accepts `if_match` without the quotes, but other S3-compatible
//! stores may not; keep the quotes.)
//!
//! # Assumptions (valid for immutable, flat checkpoint directories)
//!
//! - A name is either a file or a directory, never both (no S3 "shadow" object/prefix pair); a
//!   Redis hit short-circuits the shadow detection that the S3 path performs.
//! - File mtime is reported as the mount time and storage class as standard; checkpoint loaders
//!   don't depend on either.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
#[cfg(test)]
use std::sync::Mutex;
use std::time::Duration;

use redis::RedisResult;
use redis::aio::{ConnectionManager, ConnectionManagerConfig};
use thiserror::Error;
use tokio::runtime::{Builder as TokioRuntimeBuilder, Runtime as TokioRuntime};
use tracing::{debug, warn};

use crate::metablock::InodeKind;

const DEFAULT_TIMEOUT: Duration = Duration::from_millis(50);
/// Cap the reconnection backoff so a recovered Redis is picked back up promptly.
const MAX_RECONNECT_DELAY: Duration = Duration::from_secs(2);
const MAX_REDIS_READDIR_ENTRIES: usize = 100_000;
const CHILD_FIELD_PREFIX: &str = "child/";
const COMPLETE_FIELD: &str = "complete";
const VALUE_SEPARATOR: char = '|';

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedisMetaConfig {
    pub endpoint: String,
    pub timeout: Duration,
}

impl RedisMetaConfig {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RedisMetaEntry {
    pub name: String,
    pub meta: RemoteMeta,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RemoteMeta {
    File { size: usize, etag: Box<str> },
    Directory,
}

impl RemoteMeta {
    pub fn kind(&self) -> InodeKind {
        match self {
            Self::File { .. } => InodeKind::File,
            Self::Directory => InodeKind::Directory,
        }
    }
}

pub(super) struct RedisMeta {
    config: RedisMetaConfig,
    bucket: String,
    runtime: TokioRuntime,
    connection: ConnectionManager,
}

pub(super) enum RedisMetaSource {
    Live(RedisMeta),
    #[cfg(test)]
    Static(StaticRedisMeta),
}

#[cfg(test)]
pub(super) struct StaticRedisMeta {
    lookups: Mutex<HashMap<(String, String), RemoteMeta>>,
    readdirs: Mutex<HashMap<String, Vec<RedisMetaEntry>>>,
}

impl fmt::Debug for RedisMetaSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Live(redis_meta) => f.debug_tuple("Live").field(redis_meta).finish(),
            #[cfg(test)]
            Self::Static(_) => f.write_str("StaticRedisMeta"),
        }
    }
}

impl RedisMetaSource {
    pub async fn lookup(&self, parent_key: &str, name: &str) -> Option<RemoteMeta> {
        match self {
            Self::Live(redis_meta) => redis_meta.lookup(parent_key, name).await,
            #[cfg(test)]
            Self::Static(redis_meta) => redis_meta.lookup(parent_key, name),
        }
    }

    pub async fn readdir(&self, parent_key: &str) -> Option<Vec<RedisMetaEntry>> {
        match self {
            Self::Live(redis_meta) => redis_meta.readdir(parent_key).await,
            #[cfg(test)]
            Self::Static(redis_meta) => redis_meta.readdir(parent_key),
        }
    }

    #[cfg(test)]
    pub fn for_tests(
        lookups: HashMap<(String, String), RemoteMeta>,
        readdirs: HashMap<String, Vec<RedisMetaEntry>>,
    ) -> Self {
        Self::Static(StaticRedisMeta {
            lookups: Mutex::new(lookups),
            readdirs: Mutex::new(readdirs),
        })
    }
}

#[cfg(test)]
impl StaticRedisMeta {
    fn lookup(&self, parent_key: &str, name: &str) -> Option<RemoteMeta> {
        self.lookups
            .lock()
            .unwrap()
            .get(&(parent_key.to_owned(), name.to_owned()))
            .cloned()
    }

    fn readdir(&self, parent_key: &str) -> Option<Vec<RedisMetaEntry>> {
        self.readdirs.lock().unwrap().get(parent_key).cloned()
    }
}

impl fmt::Debug for RedisMeta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisMeta")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl RedisMeta {
    pub fn connect(config: RedisMetaConfig, bucket: impl Into<String>) -> Result<Self, RedisMetaError> {
        let runtime = TokioRuntimeBuilder::new_multi_thread()
            .worker_threads(1)
            .thread_name("mountpoint-redis-meta")
            .enable_io()
            .enable_time()
            .build()
            .map_err(RedisMetaError::Runtime)?;

        // A malformed endpoint is a configuration error and disables Redis for this mount; a
        // reachability problem is not; the lazy manager below connects on first use and keeps
        // retrying in the background, so Redis being down at mount time (or dropping later) just
        // means we fall back to S3 until it recovers.
        let client = redis::Client::open(config.endpoint.as_str())?;
        let manager_config = ConnectionManagerConfig::new()
            .set_connection_timeout(Some(config.timeout))
            .set_response_timeout(Some(config.timeout))
            .set_max_delay(MAX_RECONNECT_DELAY);

        // `get_connection_manager_lazy` spawns the manager's background task on the current
        // runtime, so it must run inside the dedicated runtime's context.
        let connection = {
            let _guard = runtime.enter();
            client.get_connection_manager_lazy(manager_config)?
        };

        Ok(Self {
            config,
            bucket: bucket.into(),
            runtime,
            connection,
        })
    }

    pub async fn lookup(&self, parent_key: &str, name: &str) -> Option<RemoteMeta> {
        let redis_key = self.redis_key_for_dir(parent_key);
        let field = redis_child_field(name);

        match self
            .query(move |mut connection| async move {
                let mut pipeline = redis::pipe();
                pipeline
                    .cmd("HGET")
                    .arg(&redis_key)
                    .arg(&field)
                    .cmd("HLEN")
                    .arg(&redis_key)
                    .cmd("HGET")
                    .arg(&redis_key)
                    .arg(COMPLETE_FIELD);
                pipeline
                    .query_async::<(Option<String>, usize, Option<String>)>(&mut connection)
                    .await
            })
            .await
        {
            Ok((_, _, None)) => {
                metrics::counter!("redis_meta.lookup_incomplete").increment(1);
                debug!(parent_key, name, "Redis metadata lookup skipped incomplete directory");
                None
            }
            Ok((value, hash_len, Some(complete))) => {
                let complete_count = match parse_complete_count(&complete) {
                    Ok(complete_count) => complete_count,
                    Err(error) => {
                        metrics::counter!("redis_meta.lookup_error").increment(1);
                        warn!(
                            ?error,
                            parent_key, name, complete, "invalid Redis metadata complete marker; falling back to S3"
                        );
                        return None;
                    }
                };
                if !complete_count_matches_hash_len(complete_count, hash_len) {
                    metrics::counter!("redis_meta.lookup_incomplete").increment(1);
                    debug!(
                        parent_key,
                        name, complete_count, hash_len, "Redis metadata lookup skipped incomplete directory"
                    );
                    return None;
                }

                match value {
                    Some(value) => match parse_remote_meta(&value) {
                        Ok(meta) => {
                            metrics::counter!("redis_meta.lookup_hit").increment(1);
                            Some(meta)
                        }
                        Err(error) => {
                            metrics::counter!("redis_meta.lookup_error").increment(1);
                            warn!(
                                ?error,
                                parent_key, name, "invalid Redis metadata lookup value; falling back to S3"
                            );
                            None
                        }
                    },
                    None => {
                        metrics::counter!("redis_meta.lookup_miss").increment(1);
                        debug!(parent_key, name, "Redis metadata lookup miss");
                        None
                    }
                }
            }
            Err(error) => {
                metrics::counter!("redis_meta.lookup_error").increment(1);
                warn!(
                    ?error,
                    parent_key, name, "Redis metadata lookup failed; falling back to S3"
                );
                None
            }
        }
    }

    pub async fn readdir(&self, parent_key: &str) -> Option<Vec<RedisMetaEntry>> {
        let redis_key = self.redis_key_for_dir(parent_key);

        let complete_count = match self
            .query(move |mut connection| async move {
                let mut pipeline = redis::pipe();
                pipeline
                    .cmd("HLEN")
                    .arg(&redis_key)
                    .cmd("HGET")
                    .arg(&redis_key)
                    .arg(COMPLETE_FIELD);
                pipeline.query_async::<(usize, Option<String>)>(&mut connection).await
            })
            .await
        {
            Ok((_, None)) => {
                metrics::counter!("redis_meta.readdir_miss").increment(1);
                debug!(parent_key, "Redis metadata readdir skipped incomplete directory");
                return None;
            }
            Ok((hash_len, Some(complete))) => match parse_complete_count(&complete) {
                Ok(complete_count)
                    if complete_count_matches_hash_len(complete_count, hash_len)
                        && complete_count <= MAX_REDIS_READDIR_ENTRIES =>
                {
                    complete_count
                }
                Ok(complete_count) => {
                    metrics::counter!("redis_meta.readdir_incomplete").increment(1);
                    debug!(
                        parent_key,
                        complete_count, hash_len, "Redis metadata readdir skipped incomplete or too-large directory"
                    );
                    return None;
                }
                Err(error) => {
                    metrics::counter!("redis_meta.readdir_error").increment(1);
                    warn!(
                        ?error,
                        parent_key, complete, "invalid Redis metadata complete marker; falling back to S3"
                    );
                    return None;
                }
            },
            Err(error) => {
                metrics::counter!("redis_meta.readdir_error").increment(1);
                warn!(?error, parent_key, "Redis metadata readdir failed; falling back to S3");
                return None;
            }
        };

        let redis_key = self.redis_key_for_dir(parent_key);
        match self
            .query(move |mut connection| async move {
                redis::cmd("HGETALL")
                    .arg(&redis_key)
                    .query_async::<HashMap<String, String>>(&mut connection)
                    .await
            })
            .await
        {
            Ok(entries) => match parse_readdir_entries(entries, complete_count) {
                Ok(entries) => {
                    metrics::counter!("redis_meta.readdir_hit").increment(1);
                    Some(entries)
                }
                Err(error) => {
                    metrics::counter!("redis_meta.readdir_error").increment(1);
                    warn!(
                        ?error,
                        parent_key, "invalid Redis metadata readdir value; falling back to S3"
                    );
                    None
                }
            },
            Err(error) => {
                metrics::counter!("redis_meta.readdir_error").increment(1);
                warn!(?error, parent_key, "Redis metadata readdir failed; falling back to S3");
                None
            }
        }
    }

    fn redis_key_for_dir(&self, dir_key: &str) -> String {
        redis_key_for_dir(&self.bucket, dir_key)
    }
}

fn redis_key_for_dir(bucket: &str, dir_key: &str) -> String {
    format!("{bucket}/{dir_key}")
}

fn redis_child_field(name: &str) -> String {
    format!("{CHILD_FIELD_PREFIX}{name}")
}

fn parse_complete_count(value: &str) -> Result<usize, RedisMetaError> {
    value
        .parse()
        .map_err(|_| RedisMetaError::InvalidValue(value.to_owned()))
}

fn complete_count_matches_hash_len(complete_count: usize, hash_len: usize) -> bool {
    hash_len == complete_count.saturating_add(1)
}

fn parse_readdir_entries(
    mut entries: HashMap<String, String>,
    expected_count: usize,
) -> Result<Vec<RedisMetaEntry>, RedisMetaError> {
    let Some(complete) = entries.remove(COMPLETE_FIELD) else {
        return Err(RedisMetaError::InvalidValue("missing complete marker".to_owned()));
    };
    let complete_count = parse_complete_count(&complete)?;
    if complete_count != expected_count || entries.len() != expected_count {
        return Err(RedisMetaError::InvalidValue(format!(
            "complete marker count {complete_count} does not match {} entries",
            entries.len()
        )));
    }

    entries
        .into_iter()
        .map(|(field, value)| {
            let Some(name) = field.strip_prefix(CHILD_FIELD_PREFIX) else {
                return Err(RedisMetaError::InvalidValue(format!("unexpected field {field:?}")));
            };
            parse_remote_meta(&value)
                .map(|meta| RedisMetaEntry {
                    name: name.to_owned(),
                    meta,
                })
                .map_err(|error| RedisMetaError::InvalidValue(format!("{error}; value={value:?}")))
        })
        .collect()
}

impl RedisMeta {
    async fn query<T, F, Fut>(&self, f: F) -> Result<T, RedisMetaError>
    where
        T: Send + 'static,
        F: FnOnce(ConnectionManager) -> Fut + Send + 'static,
        Fut: Future<Output = RedisResult<T>> + Send + 'static,
    {
        let connection = self.connection.clone();
        let timeout = self.config.timeout;
        let handle = self.runtime.spawn(async move {
            match tokio::time::timeout(timeout, f(connection)).await {
                Ok(result) => result.map_err(RedisMetaError::Redis),
                Err(_) => Err(RedisMetaError::Timeout),
            }
        });

        handle.await.map_err(RedisMetaError::Join)?
    }
}

#[derive(Debug, Error)]
pub(super) enum RedisMetaError {
    #[error("failed to create Redis metadata runtime: {0}")]
    Runtime(std::io::Error),
    #[error("Redis metadata query timed out")]
    Timeout,
    #[error("Redis metadata query failed: {0}")]
    Redis(#[from] redis::RedisError),
    #[error("Redis metadata task failed: {0}")]
    Join(#[from] tokio::task::JoinError),
    #[error("Redis metadata value is invalid: {0}")]
    InvalidValue(String),
}

fn parse_remote_meta(value: &str) -> Result<RemoteMeta, RedisMetaError> {
    let mut parts = value.splitn(3, VALUE_SEPARATOR);
    let Some(kind) = parts.next() else {
        return Err(RedisMetaError::InvalidValue(value.to_owned()));
    };

    match kind {
        "F" => {
            let Some(size) = parts.next() else {
                return Err(RedisMetaError::InvalidValue(value.to_owned()));
            };
            let Some(etag) = parts.next() else {
                return Err(RedisMetaError::InvalidValue(value.to_owned()));
            };
            if etag.is_empty() {
                return Err(RedisMetaError::InvalidValue(value.to_owned()));
            }
            let size = size
                .parse()
                .map_err(|_| RedisMetaError::InvalidValue(value.to_owned()))?;
            Ok(RemoteMeta::File {
                size,
                etag: etag.into(),
            })
        }
        "D" => {
            if parts.next().is_some() {
                return Err(RedisMetaError::InvalidValue(value.to_owned()));
            }
            Ok(RemoteMeta::Directory)
        }
        _ => Err(RedisMetaError::InvalidValue(value.to_owned())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Deserialize)]
    struct RedisMetaContract {
        bucket: String,
        prefix: String,
        hashes: HashMap<String, HashMap<String, String>>,
    }

    #[test]
    fn parse_file_meta() {
        assert_eq!(
            parse_remote_meta("F|42|abc123").unwrap(),
            RemoteMeta::File {
                size: 42,
                etag: "abc123".into(),
            }
        );
    }

    #[test]
    fn parse_file_meta_allows_separator_in_etag() {
        assert_eq!(
            parse_remote_meta("F|42|etag|with|separator").unwrap(),
            RemoteMeta::File {
                size: 42,
                etag: "etag|with|separator".into(),
            }
        );
    }

    #[test]
    fn parse_directory_meta() {
        assert_eq!(parse_remote_meta("D").unwrap(), RemoteMeta::Directory);
    }

    #[test]
    fn parse_invalid_meta() {
        for value in [
            "",
            "F",
            "F|42",
            "F||etag",
            "F|NaN|etag",
            "F|42|",
            "X|1|etag",
            // A directory value carries no extra fields; trailing junk must fall back to S3.
            "D|extra",
        ] {
            assert!(parse_remote_meta(value).is_err(), "value should be invalid: {value:?}");
        }
    }

    #[test]
    fn redis_key_includes_bucket() {
        assert_eq!(redis_key_for_dir("bucket-a", "prefix/dir/"), "bucket-a/prefix/dir/");
        assert_ne!(
            redis_key_for_dir("bucket-a", "prefix/dir/"),
            redis_key_for_dir("bucket-b", "prefix/dir/")
        );
    }

    #[test]
    fn parse_complete_count_value() {
        assert_eq!(parse_complete_count("0").unwrap(), 0);
        assert_eq!(parse_complete_count("42").unwrap(), 42);
        assert!(parse_complete_count("").is_err());
        assert!(parse_complete_count("NaN").is_err());
    }

    #[test]
    fn complete_count_must_match_hash_len() {
        assert!(complete_count_matches_hash_len(0, 1));
        assert!(complete_count_matches_hash_len(2, 3));
        assert!(!complete_count_matches_hash_len(2, 2));
        assert!(!complete_count_matches_hash_len(2, 4));
    }

    #[test]
    fn parse_readdir_entries_with_complete_marker() {
        let mut entries = HashMap::new();
        entries.insert(COMPLETE_FIELD.to_owned(), "2".to_owned());
        entries.insert(redis_child_field("file"), "F|42|etag".to_owned());
        entries.insert(redis_child_field("dir"), "D".to_owned());

        let parsed = parse_readdir_entries(entries, 2).unwrap();
        assert_eq!(parsed.len(), 2);
        assert!(
            parsed
                .iter()
                .any(|entry| entry.name == "dir" && entry.meta == RemoteMeta::Directory)
        );
        assert!(parsed.iter().any(|entry| {
            entry.name == "file"
                && entry.meta
                    == (RemoteMeta::File {
                        size: 42,
                        etag: "etag".into(),
                    })
        }));
    }

    #[test]
    fn parse_readdir_entries_rejects_incomplete_hash() {
        let mut entries = HashMap::new();
        entries.insert(redis_child_field("file"), "F|42|etag".to_owned());
        assert!(parse_readdir_entries(entries, 1).is_err());

        let mut entries = HashMap::new();
        entries.insert(COMPLETE_FIELD.to_owned(), "2".to_owned());
        entries.insert(redis_child_field("file"), "F|42|etag".to_owned());
        assert!(parse_readdir_entries(entries, 2).is_err());
    }

    #[test]
    fn parse_readdir_entries_rejects_unprefixed_child_field() {
        let mut entries = HashMap::new();
        entries.insert(COMPLETE_FIELD.to_owned(), "1".to_owned());
        entries.insert("file".to_owned(), "F|42|etag".to_owned());
        assert!(parse_readdir_entries(entries, 1).is_err());
    }

    #[test]
    fn redis_schema_contract_fixture_is_parseable() {
        let fixture: RedisMetaContract =
            serde_json::from_str(include_str!("../../../tools/redis-meta-contract.json")).unwrap();
        assert!(
            fixture
                .hashes
                .contains_key(&redis_key_for_dir(&fixture.bucket, &fixture.prefix))
        );

        for (key, hash) in fixture.hashes {
            assert!(key.starts_with(&format!("{}/", fixture.bucket)));
            let expected_count = parse_complete_count(hash.get(COMPLETE_FIELD).expect("complete marker")).unwrap();
            let parsed = parse_readdir_entries(hash, expected_count).unwrap();
            assert_eq!(parsed.len(), expected_count);
        }
    }
}
