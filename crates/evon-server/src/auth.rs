//! Multi-user, multi-key API authentication, quotas, usage accounting, and tenant cache isolation.
//!
//! Stores only SHA-256 digests of API keys (never plaintext secrets) and uses constant-time digest
//! comparisons via [`subtle::ConstantTimeEq`]. Keys follow the `evk_<43 base64url chars>` format
//! (256 bits of OS CSPRNG entropy via `getrandom`), matching `evoninfer`'s key model while adding:
//!
//! - Optional `user_id` grouping so one user may hold multiple individually revocable keys.
//! - Per-key sliding-window RPM (`rpm_limit`) and concurrency (`max_inflight`) quotas.
//! - Atomic `0o600` JSON persistence containing digests and metadata only.
//! - Per-user / per-key usage snapshots and tenant-isolated `prompt_cache_key` derivation.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;

/// Maximum number of active issued application keys allowed simultaneously.
pub const MAX_API_KEYS: usize = 64;

/// Authorization role attached to an API key.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum KeyRole {
    /// Owner/admin key allowed to issue/revoke keys and inspect global usage.
    Admin,
    /// Standard tenant key restricted to inference and model-listing endpoints.
    User,
}

/// Request body for `POST /admin/keys`.
#[derive(Debug, Clone, Deserialize)]
pub struct CreateKeyRequest {
    /// Printable human label (1..=64 characters).
    pub name: String,
    /// Optional owning user identifier (defaults to trimmed `name`).
    #[serde(default)]
    pub user_id: Option<String>,
    /// Key role (defaults to [`KeyRole::User`]).
    #[serde(default)]
    pub role: Option<KeyRole>,
    /// Optional sliding 60-second requests-per-minute quota.
    #[serde(default)]
    pub rpm_limit: Option<u32>,
    /// Optional maximum simultaneous in-flight requests allowed for this key.
    #[serde(default)]
    pub max_inflight: Option<usize>,
}

/// One-time response returned by `POST /admin/keys` containing the plaintext `evk_` secret.
#[derive(Debug, Clone, Serialize)]
pub struct IssuedKey {
    /// Unique 16-char lowercase hex identifier.
    pub id: String,
    /// Human-readable label.
    pub name: String,
    /// Tenant/user identifier.
    pub user_id: String,
    /// Assigned authorization role.
    pub role: KeyRole,
    /// Creation timestamp (UNIX epoch milliseconds).
    pub created_ms: u64,
    /// Optional per-key RPM limit.
    pub rpm_limit: Option<u32>,
    /// Optional per-key max concurrent in-flight limit.
    pub max_inflight: Option<usize>,
    /// Plaintext bearer secret (returned once; only its SHA-256 digest is stored).
    pub key: String,
}

/// Per-key usage counters returned in admin listings and reports.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KeyUsageSnapshot {
    /// Total completed requests attributed to this key.
    pub requests_total: u64,
    /// Total backend or protocol errors attributed to this key.
    pub errors_total: u64,
    /// Total requests rejected by this key's RPM or `max_inflight` quota.
    pub rate_limited_total: u64,
    /// Total prompt tokens reported by backend responses.
    pub prompt_tokens: u64,
    /// Total completion tokens reported by backend responses.
    pub completion_tokens: u64,
    /// Requests currently in flight for this key.
    pub active_requests: usize,
    /// Timestamp (UNIX epoch ms) of the latest authenticated call, if any.
    pub last_used_ms: Option<u64>,
}

/// Public metadata for an issued key (never exposes secrets or SHA-256 digests).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeySummary {
    /// Unique 16-char lowercase hex identifier.
    pub id: String,
    /// Human-readable label.
    pub name: String,
    /// Tenant/user identifier.
    pub user_id: String,
    /// Assigned authorization role.
    pub role: KeyRole,
    /// Creation timestamp (UNIX epoch milliseconds).
    pub created_ms: u64,
    /// Timestamp (UNIX epoch ms) of the latest authenticated call, if any.
    pub last_used_ms: Option<u64>,
    /// Optional per-key RPM limit.
    pub rpm_limit: Option<u32>,
    /// Optional per-key max concurrent in-flight limit.
    pub max_inflight: Option<usize>,
    /// Live usage snapshot for this key.
    pub usage: KeyUsageSnapshot,
}

/// Aggregated usage across all keys belonging to one `user_id`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserUsageSummary {
    /// Tenant/user identifier.
    pub user_id: String,
    /// Number of active keys owned by this user.
    pub key_count: usize,
    /// Total completed requests across this user's keys.
    pub requests_total: u64,
    /// Total errors across this user's keys.
    pub errors_total: u64,
    /// Total quota rejections across this user's keys.
    pub rate_limited_total: u64,
    /// Total prompt tokens across this user's keys.
    pub prompt_tokens: u64,
    /// Total completion tokens across this user's keys.
    pub completion_tokens: u64,
    /// Current simultaneous in-flight requests across this user's keys.
    pub active_requests: usize,
}

/// Complete multi-tenant auth and usage report served by `GET /admin/usage`.
#[derive(Debug, Clone, Serialize)]
pub struct UsageReport {
    /// Whether bearer authentication is enforced on inference endpoints.
    pub auth_enabled: bool,
    /// Total requests rejected with HTTP `401`.
    pub denied_requests_total: u64,
    /// Total requests rejected with HTTP `403`.
    pub forbidden_requests_total: u64,
    /// Total requests rejected by per-key RPM or concurrency quotas.
    pub key_rate_limited_total: u64,
    /// Number of currently active issued application keys.
    pub active_keys: usize,
    /// Per-key summaries (sorted newest first).
    pub keys: Vec<KeySummary>,
    /// Aggregated per-user summaries.
    pub users: Vec<UserUsageSummary>,
}

/// Authenticated identity attached to an incoming request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedCaller {
    /// Key ID (`"owner"`, `"anonymous"`, or 16-char hex issued key ID).
    pub key_id: String,
    /// User/tenant identifier (`"owner"`, `"anonymous"`, or key's `user_id`).
    pub user_id: String,
    /// Authorization role.
    pub role: KeyRole,
    /// `true` when authentication is disabled (open local dev mode).
    pub is_anonymous: bool,
}

/// Errors produced by authentication, key management, and per-key quota checks.
#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    /// Missing or invalid bearer token (`HTTP 401`).
    #[error("{0}")]
    Unauthorized(String),
    /// Authenticated caller lacks admin privileges, or admin auth is unconfigured (`HTTP 403`).
    #[error("{0}")]
    Forbidden(String),
    /// Invalid key creation parameters or key limit exceeded (`HTTP 400`).
    #[error("{0}")]
    BadRequest(String),
    /// Target key ID does not exist (`HTTP 404`).
    #[error("{0}")]
    NotFound(String),
    /// Per-key sliding-window RPM quota exceeded (`HTTP 429`).
    #[error("{message}")]
    RateLimited {
        /// Suggested delay before retrying (seconds).
        retry_after_secs: u64,
        /// Human-readable error message.
        message: String,
    },
    /// Per-key concurrent in-flight quota exceeded (`HTTP 429`).
    #[error("{0}")]
    ConcurrencyLimited(String),
    /// Failed to persist or load the keys metadata file (`HTTP 502`).
    #[error("key storage error: {0}")]
    Storage(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedKeyRecord {
    id: String,
    name: String,
    user_id: String,
    role: KeyRole,
    digest_hex: String,
    created_ms: u64,
    last_used_ms: Option<u64>,
    rpm_limit: Option<u32>,
    max_inflight: Option<usize>,
}

struct KeyCounters {
    requests_total: AtomicU64,
    errors_total: AtomicU64,
    rate_limited_total: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    active_requests: AtomicUsize,
    last_used_ms: AtomicU64,
    rpm_window: Mutex<VecDeque<Instant>>,
}

impl KeyCounters {
    fn new(last_used_ms: Option<u64>) -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            errors_total: AtomicU64::new(0),
            rate_limited_total: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
            last_used_ms: AtomicU64::new(last_used_ms.unwrap_or(0)),
            rpm_window: Mutex::new(VecDeque::new()),
        }
    }

    fn snapshot(&self) -> KeyUsageSnapshot {
        let last = self.last_used_ms.load(Ordering::Relaxed);
        KeyUsageSnapshot {
            requests_total: self.requests_total.load(Ordering::Relaxed),
            errors_total: self.errors_total.load(Ordering::Relaxed),
            rate_limited_total: self.rate_limited_total.load(Ordering::Relaxed),
            prompt_tokens: self.prompt_tokens.load(Ordering::Relaxed),
            completion_tokens: self.completion_tokens.load(Ordering::Relaxed),
            active_requests: self.active_requests.load(Ordering::Relaxed),
            last_used_ms: (last > 0).then_some(last),
        }
    }

    fn touch_now(&self) {
        self.last_used_ms.store(now_ms(), Ordering::Relaxed);
    }
}

struct KeyEntry {
    id: String,
    name: String,
    user_id: String,
    role: KeyRole,
    digest: [u8; 32],
    digest_hex: String,
    created_ms: u64,
    rpm_limit: Option<u32>,
    max_inflight: Option<usize>,
    counters: Arc<KeyCounters>,
}

impl KeyEntry {
    fn to_persisted(&self) -> PersistedKeyRecord {
        let last = self.counters.last_used_ms.load(Ordering::Relaxed);
        PersistedKeyRecord {
            id: self.id.clone(),
            name: self.name.clone(),
            user_id: self.user_id.clone(),
            role: self.role,
            digest_hex: self.digest_hex.clone(),
            created_ms: self.created_ms,
            last_used_ms: (last > 0).then_some(last),
            rpm_limit: self.rpm_limit,
            max_inflight: self.max_inflight,
        }
    }

    fn to_summary(&self) -> KeySummary {
        let usage = self.counters.snapshot();
        KeySummary {
            id: self.id.clone(),
            name: self.name.clone(),
            user_id: self.user_id.clone(),
            role: self.role,
            created_ms: self.created_ms,
            last_used_ms: usage.last_used_ms,
            rpm_limit: self.rpm_limit,
            max_inflight: self.max_inflight,
            usage,
        }
    }
}

/// RAII guard releasing a key's active in-flight slot on drop (including SSE disconnects).
pub struct KeySlotGuard {
    counters: Arc<KeyCounters>,
}

impl Drop for KeySlotGuard {
    fn drop(&mut self) {
        self.counters
            .active_requests
            .fetch_sub(1, Ordering::Relaxed);
    }
}

/// Thread-safe multi-user / multi-key store enforcing SHA-256 digest auth and per-key quotas.
pub struct KeyStore {
    admin_digest: Option<[u8; 32]>,
    keys_file: Option<PathBuf>,
    records: RwLock<Vec<KeyEntry>>,
    owner_counters: Arc<KeyCounters>,
    anonymous_counters: Arc<KeyCounters>,
    denied_requests_total: AtomicU64,
    forbidden_requests_total: AtomicU64,
    key_rate_limited_total: AtomicU64,
}

impl KeyStore {
    /// Initializes a key store, optionally configuring an owner admin key and digest-only file.
    pub fn new(
        admin_key: Option<&str>,
        keys_file: Option<PathBuf>,
    ) -> Result<Arc<Self>, AuthError> {
        let admin_digest = admin_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|k| sha256(k.as_bytes()));

        let mut loaded = Vec::new();
        if let Some(ref path) = keys_file {
            if path.exists() {
                let raw = fs::read_to_string(path)
                    .map_err(|e| AuthError::Storage(format!("read keys file failed: {e}")))?;
                let persisted: Vec<PersistedKeyRecord> = serde_json::from_str(&raw)
                    .map_err(|e| AuthError::Storage(format!("invalid keys file JSON: {e}")))?;
                for rec in persisted {
                    let digest = decode_hex_32(&rec.digest_hex)
                        .ok_or_else(|| AuthError::Storage("invalid key digest hex".into()))?;
                    loaded.push(KeyEntry {
                        id: rec.id,
                        name: rec.name,
                        user_id: rec.user_id,
                        role: rec.role,
                        digest,
                        digest_hex: rec.digest_hex,
                        created_ms: rec.created_ms,
                        rpm_limit: rec.rpm_limit,
                        max_inflight: rec.max_inflight,
                        counters: Arc::new(KeyCounters::new(rec.last_used_ms)),
                    });
                }
            }
        }

        Ok(Arc::new(Self {
            admin_digest,
            keys_file,
            records: RwLock::new(loaded),
            owner_counters: Arc::new(KeyCounters::new(None)),
            anonymous_counters: Arc::new(KeyCounters::new(None)),
            denied_requests_total: AtomicU64::new(0),
            forbidden_requests_total: AtomicU64::new(0),
            key_rate_limited_total: AtomicU64::new(0),
        }))
    }

    /// Creates an open local development store with authentication disabled.
    #[must_use]
    pub fn open_dev() -> Arc<Self> {
        Arc::new(Self {
            admin_digest: None,
            keys_file: None,
            records: RwLock::new(Vec::new()),
            owner_counters: Arc::new(KeyCounters::new(None)),
            anonymous_counters: Arc::new(KeyCounters::new(None)),
            denied_requests_total: AtomicU64::new(0),
            forbidden_requests_total: AtomicU64::new(0),
            key_rate_limited_total: AtomicU64::new(0),
        })
    }

    /// Returns `true` when bearer authentication is enforced on public inference routes.
    #[must_use]
    pub fn auth_enabled(&self) -> bool {
        self.admin_digest.is_some()
            || self.keys_file.is_some()
            || !self
                .records
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
    }

    /// Returns the number of currently active issued keys (excluding the owner admin key).
    #[must_use]
    pub fn active_key_count(&self) -> usize {
        self.records
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Total HTTP `401` rejections observed.
    #[must_use]
    pub fn denied_requests_total(&self) -> u64 {
        self.denied_requests_total.load(Ordering::Relaxed)
    }

    /// Total HTTP `403` rejections observed.
    #[must_use]
    pub fn forbidden_requests_total(&self) -> u64 {
        self.forbidden_requests_total.load(Ordering::Relaxed)
    }

    /// Total per-key quota rejections observed.
    #[must_use]
    pub fn key_rate_limited_total(&self) -> u64 {
        self.key_rate_limited_total.load(Ordering::Relaxed)
    }

    /// Authenticates an `Authorization` header (allows anonymous caller if auth is disabled).
    pub fn authenticate(
        &self,
        auth_header: Option<&str>,
    ) -> Result<AuthenticatedCaller, AuthError> {
        if !self.auth_enabled() {
            self.anonymous_counters.touch_now();
            return Ok(AuthenticatedCaller {
                key_id: "anonymous".into(),
                user_id: "anonymous".into(),
                role: KeyRole::User,
                is_anonymous: true,
            });
        }

        let Some(token) = parse_bearer(auth_header) else {
            self.denied_requests_total.fetch_add(1, Ordering::Relaxed);
            return Err(AuthError::Unauthorized(
                "missing or malformed Authorization: Bearer header".into(),
            ));
        };
        let digest = sha256(token.as_bytes());

        if let Some(admin) = self.admin_digest {
            if bool::from(digest.ct_eq(&admin)) {
                self.owner_counters.touch_now();
                return Ok(AuthenticatedCaller {
                    key_id: "owner".into(),
                    user_id: "owner".into(),
                    role: KeyRole::Admin,
                    is_anonymous: false,
                });
            }
        }

        let records = self
            .records
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut matched: Option<AuthenticatedCaller> = None;
        // Scan all entries to avoid early-exit timing leaks.
        for entry in records.iter() {
            if bool::from(digest.ct_eq(&entry.digest)) {
                entry.counters.touch_now();
                matched = Some(AuthenticatedCaller {
                    key_id: entry.id.clone(),
                    user_id: entry.user_id.clone(),
                    role: entry.role,
                    is_anonymous: false,
                });
            }
        }

        if let Some(caller) = matched {
            Ok(caller)
        } else {
            self.denied_requests_total.fetch_add(1, Ordering::Relaxed);
            Err(AuthError::Unauthorized("invalid API key".into()))
        }
    }

    /// Requires an authenticated caller holding [`KeyRole::Admin`] (fails closed if unconfigured).
    pub fn require_admin(
        &self,
        auth_header: Option<&str>,
    ) -> Result<AuthenticatedCaller, AuthError> {
        if !self.auth_enabled() {
            self.forbidden_requests_total
                .fetch_add(1, Ordering::Relaxed);
            return Err(AuthError::Forbidden(
                "admin endpoints require --admin-key / EVON_ADMIN_KEY".into(),
            ));
        }
        let caller = self.authenticate(auth_header)?;
        if caller.role != KeyRole::Admin {
            self.forbidden_requests_total
                .fetch_add(1, Ordering::Relaxed);
            return Err(AuthError::Forbidden("admin role required".into()));
        }
        Ok(caller)
    }

    /// Issues a new high-entropy `evk_` API key, storing only its SHA-256 digest.
    pub fn issue_key(&self, req: CreateKeyRequest) -> Result<IssuedKey, AuthError> {
        let name = validate_label(&req.name, "key name")?;
        let user_id = match req.user_id.as_deref() {
            Some(u) => validate_label(u, "user_id")?,
            None => name.clone(),
        };
        let role = req.role.unwrap_or(KeyRole::User);
        if req.rpm_limit == Some(0) {
            return Err(AuthError::BadRequest(
                "rpm_limit must be >= 1 when specified".into(),
            ));
        }
        if req.max_inflight == Some(0) {
            return Err(AuthError::BadRequest(
                "max_inflight must be >= 1 when specified".into(),
            ));
        }

        let mut id_bytes = [0u8; 8];
        getrandom::fill(&mut id_bytes)
            .map_err(|e| AuthError::Storage(format!("CSPRNG failure: {e}")))?;
        let id = bytes_to_hex(&id_bytes);

        let mut secret_bytes = [0u8; 32];
        getrandom::fill(&mut secret_bytes)
            .map_err(|e| AuthError::Storage(format!("CSPRNG failure: {e}")))?;
        let secret = format!("evk_{}", URL_SAFE_NO_PAD.encode(secret_bytes));
        let digest = sha256(secret.as_bytes());
        let digest_hex = bytes_to_hex(&digest);
        let created_ms = now_ms();

        let mut records = self
            .records
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if records.len() >= MAX_API_KEYS {
            return Err(AuthError::BadRequest(format!(
                "maximum of {MAX_API_KEYS} active API keys reached; revoke an unused key first"
            )));
        }

        records.push(KeyEntry {
            id: id.clone(),
            name: name.clone(),
            user_id: user_id.clone(),
            role,
            digest,
            digest_hex,
            created_ms,
            rpm_limit: req.rpm_limit,
            max_inflight: req.max_inflight,
            counters: Arc::new(KeyCounters::new(None)),
        });

        if let Err(e) = self.persist_locked(&records) {
            records.pop();
            return Err(e);
        }

        Ok(IssuedKey {
            id,
            name,
            user_id,
            role,
            created_ms,
            rpm_limit: req.rpm_limit,
            max_inflight: req.max_inflight,
            key: secret,
        })
    }

    /// Lists all active keys sorted newest first without revealing secrets or digests.
    #[must_use]
    pub fn list_keys(&self) -> Vec<KeySummary> {
        let records = self
            .records
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out: Vec<KeySummary> = records.iter().map(KeyEntry::to_summary).collect();
        out.sort_by(|a, b| {
            b.created_ms
                .cmp(&a.created_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        out
    }

    /// Immediately revokes an issued key by its 16-char lowercase hex ID.
    pub fn revoke_key(&self, key_id: &str) -> Result<(), AuthError> {
        if !is_valid_key_id(key_id) {
            return Err(AuthError::BadRequest("invalid API key ID format".into()));
        }
        let mut records = self
            .records
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(pos) = records.iter().position(|r| r.id == key_id) else {
            return Err(AuthError::NotFound(format!("API key not found: {key_id}")));
        };
        let removed = records.remove(pos);
        if let Err(e) = self.persist_locked(&records) {
            records.insert(pos, removed);
            return Err(e);
        }
        Ok(())
    }

    /// Enforces per-key sliding-window RPM and `max_inflight` quotas, returning an RAII slot guard.
    pub fn acquire_key_quota(
        &self,
        caller: &AuthenticatedCaller,
    ) -> Result<Option<KeySlotGuard>, AuthError> {
        let counters = if caller.key_id == "owner" {
            Arc::clone(&self.owner_counters)
        } else if caller.is_anonymous {
            Arc::clone(&self.anonymous_counters)
        } else {
            let records = self
                .records
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = records.iter().find(|r| r.id == caller.key_id) else {
                self.denied_requests_total.fetch_add(1, Ordering::Relaxed);
                return Err(AuthError::Unauthorized("API key has been revoked".into()));
            };

            if let Some(max_inflight) = entry.max_inflight {
                loop {
                    let current = entry.counters.active_requests.load(Ordering::Relaxed);
                    if current >= max_inflight {
                        entry
                            .counters
                            .rate_limited_total
                            .fetch_add(1, Ordering::Relaxed);
                        self.key_rate_limited_total.fetch_add(1, Ordering::Relaxed);
                        return Err(AuthError::ConcurrencyLimited(format!(
                            "key '{}' exceeded max_inflight limit ({max_inflight})",
                            entry.name
                        )));
                    }
                    if entry
                        .counters
                        .active_requests
                        .compare_exchange_weak(
                            current,
                            current + 1,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                    {
                        break;
                    }
                }
            } else {
                entry
                    .counters
                    .active_requests
                    .fetch_add(1, Ordering::Relaxed);
            }

            // Record RPM timestamp only after concurrency admission succeeds so rejected
            // max_inflight requests do not burn the key's RPM budget.
            if let Some(limit) = entry.rpm_limit {
                let mut win = entry
                    .counters
                    .rpm_window
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let now = Instant::now();
                let window = Duration::from_secs(60);
                while let Some(&front) = win.front() {
                    if now.duration_since(front) >= window {
                        win.pop_front();
                    } else {
                        break;
                    }
                }
                if win.len() >= limit as usize {
                    entry
                        .counters
                        .active_requests
                        .fetch_sub(1, Ordering::Relaxed);
                    let retry_after = win
                        .front()
                        .map(|&f| {
                            window
                                .saturating_sub(now.duration_since(f))
                                .as_secs()
                                .max(1)
                        })
                        .unwrap_or(1);
                    entry
                        .counters
                        .rate_limited_total
                        .fetch_add(1, Ordering::Relaxed);
                    self.key_rate_limited_total.fetch_add(1, Ordering::Relaxed);
                    return Err(AuthError::RateLimited {
                        retry_after_secs: retry_after,
                        message: format!("key '{}' exceeded RPM limit ({limit}/min)", entry.name),
                    });
                }
                win.push_back(now);
            }

            return Ok(Some(KeySlotGuard {
                counters: Arc::clone(&entry.counters),
            }));
        };

        counters.active_requests.fetch_add(1, Ordering::Relaxed);
        Ok(Some(KeySlotGuard { counters }))
    }

    /// Attributes completed request counts and token usage to `key_id`.
    pub fn record_usage(
        &self,
        key_id: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
        is_error: bool,
    ) {
        let counters = if key_id == "owner" {
            Some(Arc::clone(&self.owner_counters))
        } else if key_id == "anonymous" {
            Some(Arc::clone(&self.anonymous_counters))
        } else {
            self.records
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .find(|r| r.id == key_id)
                .map(|r| Arc::clone(&r.counters))
        };
        let Some(c) = counters else {
            return;
        };
        c.requests_total.fetch_add(1, Ordering::Relaxed);
        if is_error {
            c.errors_total.fetch_add(1, Ordering::Relaxed);
        }
        if prompt_tokens > 0 {
            c.prompt_tokens.fetch_add(prompt_tokens, Ordering::Relaxed);
        }
        if completion_tokens > 0 {
            c.completion_tokens
                .fetch_add(completion_tokens, Ordering::Relaxed);
        }
        c.touch_now();
    }

    /// Builds a complete per-key and per-user usage report.
    #[must_use]
    pub fn usage_report(&self) -> UsageReport {
        let keys = self.list_keys();
        let mut by_user: BTreeMap<String, UserUsageSummary> = BTreeMap::new();
        for k in &keys {
            let entry = by_user
                .entry(k.user_id.clone())
                .or_insert_with(|| UserUsageSummary {
                    user_id: k.user_id.clone(),
                    key_count: 0,
                    requests_total: 0,
                    errors_total: 0,
                    rate_limited_total: 0,
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    active_requests: 0,
                });
            entry.key_count += 1;
            entry.requests_total += k.usage.requests_total;
            entry.errors_total += k.usage.errors_total;
            entry.rate_limited_total += k.usage.rate_limited_total;
            entry.prompt_tokens += k.usage.prompt_tokens;
            entry.completion_tokens += k.usage.completion_tokens;
            entry.active_requests += k.usage.active_requests;
        }

        UsageReport {
            auth_enabled: self.auth_enabled(),
            denied_requests_total: self.denied_requests_total(),
            forbidden_requests_total: self.forbidden_requests_total(),
            key_rate_limited_total: self.key_rate_limited_total(),
            active_keys: keys.len(),
            keys,
            users: by_user.into_values().collect(),
        }
    }

    fn persist_locked(&self, records: &[KeyEntry]) -> Result<(), AuthError> {
        let Some(ref path) = self.keys_file else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| AuthError::Storage(format!("create keys dir failed: {e}")))?;
            }
        }
        let persisted: Vec<PersistedKeyRecord> =
            records.iter().map(KeyEntry::to_persisted).collect();
        let json = serde_json::to_string_pretty(&persisted)
            .map_err(|e| AuthError::Storage(format!("serialize keys failed: {e}")))?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json.as_bytes())
            .map_err(|e| AuthError::Storage(format!("write temp keys file failed: {e}")))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
        }
        fs::rename(&tmp, path)
            .map_err(|e| AuthError::Storage(format!("rename keys file failed: {e}")))?;
        Ok(())
    }
}

/// Derives a tenant-isolated prompt-cache routing key so distinct users/keys never collide.
#[must_use]
pub fn scoped_cache_key(
    caller: &AuthenticatedCaller,
    req_user: Option<&str>,
    prompt_cache_key: Option<&str>,
) -> Option<String> {
    let raw_key = prompt_cache_key?.trim();
    if raw_key.is_empty() || raw_key.len() > 256 {
        return None;
    }
    let effective_user = req_user
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&caller.user_id);
    let material = format!("{}|{}|{raw_key}", caller.key_id, effective_user);
    let hex = sha256_hex(material.as_bytes());
    Some(hex[..24].to_string())
}

fn parse_bearer(header: Option<&str>) -> Option<&str> {
    let h = header?.trim();
    let token = h.strip_prefix("Bearer ")?.trim();
    if token.is_empty() {
        None
    } else {
        Some(token)
    }
}

fn validate_label(raw: &str, field: &str) -> Result<String, AuthError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 64 || trimmed.chars().any(char::is_control) {
        return Err(AuthError::BadRequest(format!(
            "{field} must be 1..=64 printable characters"
        )));
    }
    Ok(trimmed.to_string())
}

fn is_valid_key_id(id: &str) -> bool {
    id.len() == 16
        && id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn now_ms() -> u64 {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let bytes = s.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 digest (zero external crate dependencies).
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity((data.len() + 9 + 63) & !63);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.chunks_exact(64) {
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Lowercase hexadecimal encoding of [`sha256`].
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    bytes_to_hex(&sha256(data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_official_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn issue_authenticate_catalog_and_revoke_lifecycle() {
        let store = KeyStore::new(Some("owner-secret"), None).unwrap();
        assert!(store.auth_enabled());
        assert!(store.authenticate(None).is_err());

        let owner = store.require_admin(Some("Bearer owner-secret")).unwrap();
        assert_eq!(owner.role, KeyRole::Admin);

        let issued = store
            .issue_key(CreateKeyRequest {
                name: "alice-laptop".into(),
                user_id: Some("alice".into()),
                role: None,
                rpm_limit: None,
                max_inflight: None,
            })
            .unwrap();
        assert!(issued.key.starts_with("evk_"));
        assert_eq!(issued.key.len(), 47);

        let bearer = format!("Bearer {}", issued.key);
        let caller = store.authenticate(Some(&bearer)).unwrap();
        assert_eq!(caller.user_id, "alice");
        assert_eq!(caller.role, KeyRole::User);
        assert!(store.require_admin(Some(&bearer)).is_err());

        let catalog = store.list_keys();
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog[0].id, issued.id);
        let serialized = serde_json::to_string(&catalog).unwrap();
        assert!(!serialized.contains("evk_"));

        store.revoke_key(&issued.id).unwrap();
        assert!(store.authenticate(Some(&bearer)).is_err());
        assert!(store.revoke_key(&issued.id).is_err());
    }

    #[test]
    fn keys_file_persists_digests_only_with_zero_plaintext() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys.json");

        let store1 = KeyStore::new(Some("admin-1"), Some(path.clone())).unwrap();
        let k = store1
            .issue_key(CreateKeyRequest {
                name: "bob-ci".into(),
                user_id: Some("bob".into()),
                role: Some(KeyRole::User),
                rpm_limit: Some(30),
                max_inflight: Some(2),
            })
            .unwrap();

        let disk_text = fs::read_to_string(&path).unwrap();
        assert!(!disk_text.contains("evk_"));
        assert!(!disk_text.contains(&k.key));
        assert!(disk_text.contains(&sha256_hex(k.key.as_bytes())));

        // Reload into a fresh KeyStore instance.
        let store2 = KeyStore::new(Some("admin-1"), Some(path)).unwrap();
        let caller = store2
            .authenticate(Some(&format!("Bearer {}", k.key)))
            .unwrap();
        assert_eq!(caller.user_id, "bob");
        assert_eq!(store2.list_keys()[0].rpm_limit, Some(30));
    }

    #[test]
    fn per_key_rpm_and_max_inflight_quotas_enforced() {
        let store = KeyStore::new(Some("admin"), None).unwrap();
        let k = store
            .issue_key(CreateKeyRequest {
                name: "tight".into(),
                user_id: Some("alice".into()),
                role: None,
                rpm_limit: Some(2),
                max_inflight: Some(1),
            })
            .unwrap();
        let caller = store
            .authenticate(Some(&format!("Bearer {}", k.key)))
            .unwrap();

        let g1 = store.acquire_key_quota(&caller).unwrap();
        // Second simultaneous request rejected by max_inflight = 1.
        assert!(matches!(
            store.acquire_key_quota(&caller),
            Err(AuthError::ConcurrencyLimited(_))
        ));
        drop(g1);

        // RPM counter already recorded 1 valid admission, so 2nd succeeds, 3rd hits RPM=2.
        let g2 = store.acquire_key_quota(&caller).unwrap();
        drop(g2);
        assert!(matches!(
            store.acquire_key_quota(&caller),
            Err(AuthError::RateLimited { .. })
        ));
    }

    #[test]
    fn scoped_cache_key_isolates_tenants() {
        let alice = AuthenticatedCaller {
            key_id: "k1".into(),
            user_id: "alice".into(),
            role: KeyRole::User,
            is_anonymous: false,
        };
        let bob = AuthenticatedCaller {
            key_id: "k2".into(),
            user_id: "bob".into(),
            role: KeyRole::User,
            is_anonymous: false,
        };
        let a1 = scoped_cache_key(&alice, None, Some("ci-review")).unwrap();
        let a2 = scoped_cache_key(&alice, None, Some("ci-review")).unwrap();
        let b1 = scoped_cache_key(&bob, None, Some("ci-review")).unwrap();
        assert_eq!(a1, a2);
        assert_ne!(a1, b1);
        assert_eq!(scoped_cache_key(&alice, None, Some("   ")), None);
    }
}
