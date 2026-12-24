//! Live process physical-memory sampling (`proc_pid_rusage` on macOS).

use evon_core::MemorySnapshot;

/// Reads the current process's dirty physical footprint and resident set size.
#[must_use]
pub fn read_process_memory(active_shard_bytes: u64) -> MemorySnapshot {
    #[cfg(target_os = "macos")]
    {
        let mut usage: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
        let pid = unsafe { libc::getpid() };
        // SAFETY: `usage` is a valid zero-initialized `rusage_info_v4` matching `RUSAGE_INFO_V4`.
        let rc = unsafe {
            libc::proc_pid_rusage(
                pid,
                libc::RUSAGE_INFO_V4,
                (&mut usage as *mut libc::rusage_info_v4).cast(),
            )
        };
        if rc == 0 {
            return MemorySnapshot {
                active_shard_bytes,
                dirty_footprint_bytes: usage.ri_phys_footprint,
                rss_bytes: usage.ri_resident_size,
                swap_delta_bytes: 0,
            };
        }
    }

    MemorySnapshot {
        active_shard_bytes,
        dirty_footprint_bytes: 0,
        rss_bytes: 0,
        swap_delta_bytes: 0,
    }
}
