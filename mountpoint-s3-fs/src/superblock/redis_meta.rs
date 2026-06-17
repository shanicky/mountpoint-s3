//! Read-only Redis metadata source used to short-circuit S3 `HeadObject` + `ListObjectsV2`
//! during `lookup`/`readdir`.
//!
//! Mountpoint only ever READS from Redis here — it never writes or backfills. The data is
//! expected to be populated by an external process when checkpoints are synced. Any miss,
//! timeout, parse error, or connection failure returns `None` so the caller transparently falls
//! back to S3; Redis is never on the critical path for correctness.
//!
//! # Schema contract (must match the external writer)
//!
//! One Redis HASH per directory:
//! - KEY   = the directory's full S3 key, i.e. `<mount-prefix><dir-path>/`. It INCLUDES the mount
//!           prefix and ALWAYS ends with `/` (exactly what `full_key_for_inode` produces).
//! - FIELD = the immediate child name (no `/`).
//! - VALUE = `F\x1f<etag>\x1f<size>` for a regular file, or `D` for a subdirectory, where `\x1f`
//!           is the ASCII unit separator (0x1F).
//!
//! `lookup`  = `HGET    <dir-key> <child-name>`
//! `readdir` = `HGETALL <dir-key>`
//!
//! ## etag must be correct
//!
//! Mountpoint pins every data GET with `if_match` using the stored etag, so the value MUST be the
//! object's real etag. A wrong etag makes reads fail with `ESTALE` ("stale file handle") — the 412
//! precondition is NOT retried or fallen back to S3, it fails the read. Store the etag verbatim as
//! S3 returns it, INCLUDING the surrounding double quotes (e.g.
//! `"d41d8cd98f00b204e9800998ecf8427e-3"`), so it is byte-identical to what mountpoint's native S3
//! path would hold. (AWS S3 also accepts `if_match` without the quotes, but other S3-compatible
//! stores may not — keep the quotes.)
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
const FIELD_SEPARATOR: char = '\x1f';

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
    runtime: TokioRuntime,
    connection: ConnectionManager,
}

impl fmt::Debug for RedisMeta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisMeta")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl RedisMeta {
    pub fn connect(config: RedisMetaConfig) -> Result<Self, RedisMetaError> {
        let runtime = TokioRuntimeBuilder::new_multi_thread()
            .worker_threads(1)
            .thread_name("mountpoint-redis-meta")
            .enable_io()
            .enable_time()
            .build()
            .map_err(RedisMetaError::Runtime)?;

        // A malformed endpoint is a configuration error and disables Redis for this mount; a
        // reachability problem is not — the lazy manager below connects on first use and keeps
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
            runtime,
            connection,
        })
    }

    pub async fn lookup(&self, parent_key: &str, name: &str) -> Option<RemoteMeta> {
        let key = parent_key.to_owned();
        let field = name.to_owned();

        match self
            .query(move |mut connection| async move {
                redis::cmd("HGET")
                    .arg(&key)
                    .arg(&field)
                    .query_async::<Option<String>>(&mut connection)
                    .await
            })
            .await
        {
            Ok(Some(value)) => match parse_remote_meta(&value) {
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
            Ok(None) => {
                metrics::counter!("redis_meta.lookup_miss").increment(1);
                debug!(parent_key, name, "Redis metadata lookup miss");
                None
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
        let key = parent_key.to_owned();

        match self
            .query(move |mut connection| async move {
                redis::cmd("HGETALL")
                    .arg(&key)
                    .query_async::<HashMap<String, String>>(&mut connection)
                    .await
            })
            .await
        {
            Ok(entries) if entries.is_empty() => {
                metrics::counter!("redis_meta.readdir_miss").increment(1);
                debug!(parent_key, "Redis metadata readdir miss");
                None
            }
            Ok(entries) => match entries
                .into_iter()
                .map(|(name, value)| {
                    parse_remote_meta(&value)
                        .map(|meta| RedisMetaEntry { name, meta })
                        .map_err(|error| (error, value))
                })
                .collect::<Result<Vec<_>, _>>()
            {
                Ok(entries) => {
                    metrics::counter!("redis_meta.readdir_hit").increment(1);
                    Some(entries)
                }
                Err((error, value)) => {
                    metrics::counter!("redis_meta.readdir_error").increment(1);
                    warn!(
                        ?error,
                        parent_key, value, "invalid Redis metadata readdir value; falling back to S3"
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
    let mut parts = value.split(FIELD_SEPARATOR);
    let Some(kind) = parts.next() else {
        return Err(RedisMetaError::InvalidValue(value.to_owned()));
    };

    match kind {
        "F" => {
            let Some(etag) = parts.next() else {
                return Err(RedisMetaError::InvalidValue(value.to_owned()));
            };
            let Some(size) = parts.next() else {
                return Err(RedisMetaError::InvalidValue(value.to_owned()));
            };
            if parts.next().is_some() || etag.is_empty() {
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

    #[test]
    fn parse_file_meta() {
        let value = format!("F{FIELD_SEPARATOR}abc123{FIELD_SEPARATOR}42");
        assert_eq!(
            parse_remote_meta(&value).unwrap(),
            RemoteMeta::File {
                size: 42,
                etag: "abc123".into(),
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
            "F\x1fetag",
            "F\x1f\x1f1",
            "F\x1fetag\x1fNaN",
            "X\x1fetag\x1f1",
            // A directory value carries no extra fields; trailing junk must fall back to S3.
            "D\x1f\x1f0",
            "D\x1fextra",
        ] {
            assert!(parse_remote_meta(value).is_err(), "value should be invalid: {value:?}");
        }
    }
}
