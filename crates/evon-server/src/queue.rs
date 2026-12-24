//! Bounded concurrency control and 2:1 tool-followup priority queue for `evon-server`.
//!
//! Combines a fast-fail admission semaphore (`max_concurrent + max_queue_depth`) with a two-lane
//! execution scheduler:
//!
//! - [`QueuePriority::ToolFollowup`] (`role == "tool"` on the final message) receives a 2:1
//!   fast-lane over [`QueuePriority::Ordinary`] requests so multi-turn coding agents finish open
//!   tool loops quickly without starving new prompts.
//! - Waiting requests enforce a bounded [`SchedulerConfig::queue_timeout_ms`] deadline.
//! - [`ExecutionPermit`] is an RAII guard that keeps both the admission slot and active execution
//!   slot reserved for the full lifetime of a request (including SSE streaming bodies) and releases
//!   them cleanly on completion, error, or early client disconnect.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{oneshot, OwnedSemaphorePermit, Semaphore, TryAcquireError};

/// Configuration controlling admission capacity, execution concurrency, and queue timeout.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Maximum number of requests actively executing on the backend at once.
    ///
    /// Floors to `1` so misconfigured zero values cannot permanently deadlock the server.
    pub max_concurrent: usize,
    /// Maximum number of admitted requests allowed to wait behind active executions.
    pub max_queue_depth: usize,
    /// Maximum time (milliseconds) a queued request may wait for an execution slot.
    pub queue_timeout_ms: u64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_concurrent: 1,
            max_queue_depth: 16,
            queue_timeout_ms: 30_000,
        }
    }
}

impl SchedulerConfig {
    /// Normalized active execution concurrency (always at least `1`).
    #[must_use]
    pub fn effective_max_concurrent(self) -> usize {
        self.max_concurrent.max(1)
    }

    /// Total admission capacity (`effective_max_concurrent + max_queue_depth`).
    #[must_use]
    pub fn admission_capacity(self) -> usize {
        self.effective_max_concurrent()
            .saturating_add(self.max_queue_depth)
    }
}

/// Dispatch priority lane for an admitted inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueuePriority {
    /// New or regular conversation turns.
    Ordinary,
    /// Continuation of an active agent tool loop (`role == "tool"` on the last message).
    ToolFollowup,
}

/// Errors returned when a request cannot acquire an execution permit.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum QueueError {
    /// Admission gate (`max_concurrent + max_queue_depth`) is completely saturated.
    #[error("request queue is full")]
    QueueFull,
    /// Request waited past `queue_timeout_ms` without receiving an execution slot.
    #[error("request timed out waiting in queue after {waited_ms} ms")]
    Timeout {
        /// Elapsed queue wait duration in milliseconds.
        waited_ms: u64,
    },
    /// Server is shutting down and no longer dispatches queued requests.
    #[error("server is shutting down; queue closed")]
    Closed,
}

/// Point-in-time snapshot of scheduler gauges and cumulative counters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerStats {
    /// Configured effective maximum concurrent executions.
    pub max_concurrent: usize,
    /// Configured maximum queued waiters behind active executions.
    pub max_queue_depth: usize,
    /// Requests currently executing on the backend.
    pub active: usize,
    /// Requests currently waiting in either priority lane.
    pub queued: usize,
    /// High-water mark of `active + queued`.
    pub peak_outstanding: usize,
    /// Total requests rejected immediately with `QueueFull`.
    pub rejected_queue_full: u64,
    /// Total queued requests aborted due to `queue_timeout_ms`.
    pub timed_out: u64,
    /// Cumulative milliseconds spent waiting in queue across granted permits.
    pub queue_wait_ms_total: u64,
    /// Total queued tool-followup requests dispatched ahead via the 2:1 fast-lane.
    pub followup_fastlane_total: u64,
}

struct Waiter {
    ticket: u64,
    tx: oneshot::Sender<()>,
}

struct SchedulerInner {
    active: usize,
    max_concurrent: usize,
    closed: bool,
    next_ticket: u64,
    consecutive_followups: usize,
    followups: VecDeque<Waiter>,
    ordinary: VecDeque<Waiter>,
}

impl SchedulerInner {
    fn queued_len(&self) -> usize {
        self.followups.len() + self.ordinary.len()
    }

    fn pop_next_waiter(&mut self) -> Option<(Waiter, bool)> {
        if !self.followups.is_empty()
            && (self.ordinary.is_empty() || self.consecutive_followups < 2)
        {
            self.consecutive_followups += 1;
            self.followups.pop_front().map(|w| (w, true))
        } else if let Some(w) = self.ordinary.pop_front() {
            self.consecutive_followups = 0;
            Some((w, false))
        } else {
            None
        }
    }

    fn remove_ticket(&mut self, ticket: u64, priority: QueuePriority) -> bool {
        let queue = match priority {
            QueuePriority::ToolFollowup => &mut self.followups,
            QueuePriority::Ordinary => &mut self.ordinary,
        };
        if let Some(pos) = queue.iter().position(|w| w.ticket == ticket) {
            queue.remove(pos);
            true
        } else {
            false
        }
    }
}

/// Shared bounded admission gate and 2:1 priority execution scheduler.
pub struct RequestScheduler {
    config: SchedulerConfig,
    admission: Arc<Semaphore>,
    inner: Mutex<SchedulerInner>,
    active_gauge: AtomicUsize,
    queued_gauge: AtomicUsize,
    peak_outstanding: AtomicUsize,
    rejected_queue_full: AtomicU64,
    timed_out: AtomicU64,
    queue_wait_ms_total: AtomicU64,
    followup_fastlane_total: AtomicU64,
}

impl RequestScheduler {
    /// Creates a new scheduler sized according to `config`.
    #[must_use]
    pub fn new(config: SchedulerConfig) -> Arc<Self> {
        let max_concurrent = config.effective_max_concurrent();
        let total_admission = config.admission_capacity();
        Arc::new(Self {
            config: SchedulerConfig {
                max_concurrent,
                ..config
            },
            admission: Arc::new(Semaphore::new(total_admission)),
            inner: Mutex::new(SchedulerInner {
                active: 0,
                max_concurrent,
                closed: false,
                next_ticket: 0,
                consecutive_followups: 0,
                followups: VecDeque::new(),
                ordinary: VecDeque::new(),
            }),
            active_gauge: AtomicUsize::new(0),
            queued_gauge: AtomicUsize::new(0),
            peak_outstanding: AtomicUsize::new(0),
            rejected_queue_full: AtomicU64::new(0),
            timed_out: AtomicU64::new(0),
            queue_wait_ms_total: AtomicU64::new(0),
            followup_fastlane_total: AtomicU64::new(0),
        })
    }

    /// Returns the effective configuration.
    #[must_use]
    pub fn config(&self) -> SchedulerConfig {
        self.config
    }

    /// Returns a point-in-time snapshot of scheduler gauges and counters.
    #[must_use]
    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            max_concurrent: self.config.max_concurrent,
            max_queue_depth: self.config.max_queue_depth,
            active: self.active_gauge.load(Ordering::Relaxed),
            queued: self.queued_gauge.load(Ordering::Relaxed),
            peak_outstanding: self.peak_outstanding.load(Ordering::Relaxed),
            rejected_queue_full: self.rejected_queue_full.load(Ordering::Relaxed),
            timed_out: self.timed_out.load(Ordering::Relaxed),
            queue_wait_ms_total: self.queue_wait_ms_total.load(Ordering::Relaxed),
            followup_fastlane_total: self.followup_fastlane_total.load(Ordering::Relaxed),
        }
    }

    /// Attempts to acquire an execution permit using non-blocking admission and a bounded wait.
    pub async fn acquire(
        self: &Arc<Self>,
        priority: QueuePriority,
    ) -> Result<ExecutionPermit, QueueError> {
        let admission_permit = match Arc::clone(&self.admission).try_acquire_owned() {
            Ok(p) => p,
            Err(TryAcquireError::NoPermits) => {
                self.rejected_queue_full.fetch_add(1, Ordering::Relaxed);
                return Err(QueueError::QueueFull);
            }
            Err(TryAcquireError::Closed) => return Err(QueueError::Closed),
        };

        let enqueue_time = Instant::now();
        let (ticket, rx) = {
            let mut inner = self.lock_inner();
            if inner.closed {
                return Err(QueueError::Closed);
            }
            let outstanding = inner.active + inner.queued_len() + 1;
            self.peak_outstanding
                .fetch_max(outstanding, Ordering::Relaxed);

            // Fast path: execute immediately when a slot is free and no waiters are ahead.
            if inner.active < inner.max_concurrent
                && inner.followups.is_empty()
                && inner.ordinary.is_empty()
            {
                inner.active += 1;
                self.active_gauge.store(inner.active, Ordering::Relaxed);
                return Ok(ExecutionPermit {
                    _admission: admission_permit,
                    scheduler: Arc::clone(self),
                    wait_ms: 0,
                    priority,
                });
            }

            let ticket = inner.next_ticket;
            inner.next_ticket = inner.next_ticket.wrapping_add(1);
            let (tx, rx) = oneshot::channel();
            let waiter = Waiter { ticket, tx };
            match priority {
                QueuePriority::ToolFollowup => inner.followups.push_back(waiter),
                QueuePriority::Ordinary => inner.ordinary.push_back(waiter),
            }
            self.queued_gauge
                .store(inner.queued_len(), Ordering::Relaxed);
            (ticket, rx)
        };

        let mut drop_guard = WaiterDropGuard {
            scheduler: Arc::clone(self),
            ticket,
            priority,
            armed: true,
        };

        let wait_limit = Duration::from_millis(self.config.queue_timeout_ms);
        match tokio::time::timeout(wait_limit, rx).await {
            Ok(Ok(())) => {
                drop_guard.armed = false;
                let waited_ms =
                    u64::try_from(enqueue_time.elapsed().as_millis()).unwrap_or(u64::MAX);
                self.queue_wait_ms_total
                    .fetch_add(waited_ms, Ordering::Relaxed);
                Ok(ExecutionPermit {
                    _admission: admission_permit,
                    scheduler: Arc::clone(self),
                    wait_ms: waited_ms,
                    priority,
                })
            }
            Ok(Err(_)) => Err(QueueError::Closed),
            Err(_elapsed) => {
                let waited_ms =
                    u64::try_from(enqueue_time.elapsed().as_millis()).unwrap_or(u64::MAX);
                self.timed_out.fetch_add(1, Ordering::Relaxed);
                drop(drop_guard);
                Err(QueueError::Timeout { waited_ms })
            }
        }
    }

    /// Closes admission and immediately wakes all queued waiters with [`QueueError::Closed`].
    ///
    /// Already-active [`ExecutionPermit`] holders continue running until dropped.
    pub fn close(&self) {
        self.admission.close();
        let mut inner = self.lock_inner();
        inner.closed = true;
        inner.followups.clear();
        inner.ordinary.clear();
        self.queued_gauge.store(0, Ordering::Relaxed);
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, SchedulerInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn dispatch_next(&self, inner: &mut SchedulerInner) {
        if inner.closed {
            self.active_gauge.store(inner.active, Ordering::Relaxed);
            self.queued_gauge
                .store(inner.queued_len(), Ordering::Relaxed);
            return;
        }
        while inner.active < inner.max_concurrent {
            let Some((waiter, is_followup)) = inner.pop_next_waiter() else {
                break;
            };
            if waiter.tx.send(()).is_ok() {
                inner.active += 1;
                if is_followup {
                    self.followup_fastlane_total.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        self.active_gauge.store(inner.active, Ordering::Relaxed);
        self.queued_gauge
            .store(inner.queued_len(), Ordering::Relaxed);
    }

    fn release_active(&self) {
        let mut inner = self.lock_inner();
        inner.active = inner.active.saturating_sub(1);
        self.dispatch_next(&mut inner);
    }
}

struct WaiterDropGuard {
    scheduler: Arc<RequestScheduler>,
    ticket: u64,
    priority: QueuePriority,
    armed: bool,
}

impl Drop for WaiterDropGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut inner = self.scheduler.lock_inner();
        if !inner.remove_ticket(self.ticket, self.priority) && !inner.closed {
            // The waiter was already popped and counted as active just before cancellation.
            inner.active = inner.active.saturating_sub(1);
            self.scheduler.dispatch_next(&mut inner);
        } else {
            self.scheduler
                .queued_gauge
                .store(inner.queued_len(), Ordering::Relaxed);
        }
    }
}

/// RAII execution permit holding both an admission slot and an active backend execution slot.
pub struct ExecutionPermit {
    _admission: OwnedSemaphorePermit,
    scheduler: Arc<RequestScheduler>,
    wait_ms: u64,
    priority: QueuePriority,
}

impl ExecutionPermit {
    /// Time spent waiting in the queue before receiving this execution slot.
    #[must_use]
    pub fn wait_ms(&self) -> u64 {
        self.wait_ms
    }

    /// Priority lane assigned to this request.
    #[must_use]
    pub fn priority(&self) -> QueuePriority {
        self.priority
    }
}

impl Drop for ExecutionPermit {
    fn drop(&mut self) {
        self.scheduler.release_active();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Barrier;

    #[tokio::test]
    async fn admits_up_to_capacity_and_fast_fails_overflow() {
        let sched = RequestScheduler::new(SchedulerConfig {
            max_concurrent: 1,
            max_queue_depth: 2,
            queue_timeout_ms: 5_000,
        });
        let p1 = sched.acquire(QueuePriority::Ordinary).await.unwrap();
        assert_eq!(p1.wait_ms(), 0);

        let s2 = Arc::clone(&sched);
        let h2 = tokio::spawn(async move { s2.acquire(QueuePriority::Ordinary).await });
        let s3 = Arc::clone(&sched);
        let h3 = tokio::spawn(async move { s3.acquire(QueuePriority::Ordinary).await });

        // Wait until both waiters have entered the queue.
        for _ in 0..50 {
            if sched.stats().queued == 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(sched.stats().active, 1);
        assert_eq!(sched.stats().queued, 2);

        // 4th request exceeds max_concurrent + max_queue_depth -> immediate QueueFull.
        assert_eq!(
            sched.acquire(QueuePriority::Ordinary).await.err(),
            Some(QueueError::QueueFull)
        );
        assert_eq!(sched.stats().rejected_queue_full, 1);

        drop(p1);
        let p2 = h2.await.unwrap().unwrap();
        drop(p2);
        let p3 = h3.await.unwrap().unwrap();
        drop(p3);

        let st = sched.stats();
        assert_eq!(st.active, 0);
        assert_eq!(st.queued, 0);
        assert_eq!(st.peak_outstanding, 3);
    }

    #[tokio::test]
    async fn serializes_execution_under_max_concurrent_one() {
        let sched = RequestScheduler::new(SchedulerConfig {
            max_concurrent: 1,
            max_queue_depth: 8,
            queue_timeout_ms: 5_000,
        });
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_seen = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for _ in 0..5 {
            let s = Arc::clone(&sched);
            let cur = Arc::clone(&in_flight);
            let mx = Arc::clone(&max_seen);
            handles.push(tokio::spawn(async move {
                let _permit = s.acquire(QueuePriority::Ordinary).await.unwrap();
                let now = cur.fetch_add(1, Ordering::SeqCst) + 1;
                mx.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(15)).await;
                cur.fetch_sub(1, Ordering::SeqCst);
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
        assert_eq!(max_seen.load(Ordering::SeqCst), 1);
        assert_eq!(sched.stats().active, 0);
        assert_eq!(sched.stats().queued, 0);
    }

    #[tokio::test]
    async fn tool_followup_gets_two_to_one_fastlane_without_starving_ordinary() {
        let sched = RequestScheduler::new(SchedulerConfig {
            max_concurrent: 1,
            max_queue_depth: 10,
            queue_timeout_ms: 5_000,
        });
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let hold = sched.acquire(QueuePriority::Ordinary).await.unwrap();

        // Enqueue 1 ordinary request first, then 3 tool followups behind it.
        let mut tasks = Vec::new();
        for (label, prio) in [
            ("O1", QueuePriority::Ordinary),
            ("F1", QueuePriority::ToolFollowup),
            ("F2", QueuePriority::ToolFollowup),
            ("F3", QueuePriority::ToolFollowup),
        ] {
            let s = Arc::clone(&sched);
            let log = Arc::clone(&order);
            let start = Arc::new(Barrier::new(2));
            let s_start = Arc::clone(&start);
            tasks.push(tokio::spawn(async move {
                s_start.wait().await;
                let _p = s.acquire(prio).await.unwrap();
                log.lock().unwrap().push(label);
                tokio::time::sleep(Duration::from_millis(10)).await;
            }));
            start.wait().await;
            // Let this waiter park cleanly in deterministic order.
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(sched.stats().queued, 4);

        drop(hold);
        for t in tasks {
            t.await.unwrap();
        }
        let recorded = order.lock().unwrap().clone();
        // Exact 2:1 policy: F1, F2 run first, then O1 is served (no starvation), then F3.
        assert_eq!(recorded, vec!["F1", "F2", "O1", "F3"]);
        assert_eq!(sched.stats().followup_fastlane_total, 3);
    }

    #[tokio::test]
    async fn queue_timeout_returns_timeout_and_leaks_zero_permits() {
        let sched = RequestScheduler::new(SchedulerConfig {
            max_concurrent: 1,
            max_queue_depth: 1,
            queue_timeout_ms: 40,
        });
        let p1 = sched.acquire(QueuePriority::Ordinary).await.unwrap();
        let err = sched
            .acquire(QueuePriority::Ordinary)
            .await
            .err()
            .expect("must timeout");
        assert!(matches!(err, QueueError::Timeout { .. }));
        assert_eq!(sched.stats().timed_out, 1);
        assert_eq!(sched.stats().queued, 0);

        drop(p1);
        // Full capacity must be restored with zero leaked permits.
        let p2 = sched.acquire(QueuePriority::Ordinary).await.unwrap();
        drop(p2);
        assert_eq!(sched.stats().active, 0);
        assert_eq!(sched.stats().queued, 0);
    }

    #[tokio::test]
    async fn cancelled_waiter_frees_queue_and_admission_slots() {
        let sched = RequestScheduler::new(SchedulerConfig {
            max_concurrent: 1,
            max_queue_depth: 1,
            queue_timeout_ms: 5_000,
        });
        let p1 = sched.acquire(QueuePriority::Ordinary).await.unwrap();
        let s2 = Arc::clone(&sched);
        let h2 = tokio::spawn(async move { s2.acquire(QueuePriority::Ordinary).await });
        for _ in 0..50 {
            if sched.stats().queued == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(sched.stats().queued, 1);
        h2.abort();
        let _ = h2.await;

        assert_eq!(sched.stats().queued, 0);
        drop(p1);
        let p3 = sched.acquire(QueuePriority::Ordinary).await.unwrap();
        drop(p3);
        assert_eq!(sched.stats().active, 0);
    }

    #[tokio::test]
    async fn close_rejects_new_and_unblocks_waiters_while_active_drains() {
        let sched = RequestScheduler::new(SchedulerConfig {
            max_concurrent: 1,
            max_queue_depth: 2,
            queue_timeout_ms: 5_000,
        });
        let active = sched.acquire(QueuePriority::Ordinary).await.unwrap();
        let s2 = Arc::clone(&sched);
        let waiter = tokio::spawn(async move { s2.acquire(QueuePriority::Ordinary).await });
        for _ in 0..50 {
            if sched.stats().queued == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        sched.close();
        assert_eq!(waiter.await.unwrap().err(), Some(QueueError::Closed));
        assert_eq!(
            sched.acquire(QueuePriority::Ordinary).await.err(),
            Some(QueueError::Closed)
        );
        assert_eq!(sched.stats().active, 1);
        drop(active);
        assert_eq!(sched.stats().active, 0);
        assert_eq!(sched.stats().queued, 0);
    }
}
