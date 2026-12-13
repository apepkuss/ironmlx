//! SIGTERM / SIGINT while serving: let queued prefix-cache writes finish
//! (bounded), then terminate with the same signal so the exit status is what
//! the default disposition would have produced. A second signal terminates at
//! once.

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Once;

/// Write end of the self-pipe; -1 until installed.
static WAKE_FD: AtomicI32 = AtomicI32::new(-1);
/// First signal received; 0 until then.
static RECEIVED: AtomicI32 = AtomicI32::new(0);
static INSTALL: Once = Once::new();

const SIGNALS: [libc::c_int; 2] = [libc::SIGTERM, libc::SIGINT];

extern "C" fn on_signal(signal: libc::c_int) {
    // Only async-signal-safe calls: atomics, write, signal, raise.
    if RECEIVED
        .compare_exchange(0, signal, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        unsafe {
            libc::signal(signal, libc::SIG_DFL);
            libc::raise(signal);
        }
        return;
    }
    let fd = WAKE_FD.load(Ordering::Acquire);
    if fd >= 0 {
        let byte = 1u8;
        unsafe { libc::write(fd, (&byte as *const u8).cast(), 1) };
    }
}

/// Install once per process; later calls do nothing.
pub(crate) fn install() {
    INSTALL.call_once(|| {
        if let Err(error) = try_install() {
            tracing::warn!(%error, "exit flush handler not installed; termination will not wait for prefix writes");
        }
    });
}

fn try_install() -> std::io::Result<()> {
    let mut fds = [0 as libc::c_int; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let [read_fd, write_fd] = fds;
    WAKE_FD.store(write_fd, Ordering::Release);
    std::thread::Builder::new()
        .name("ironmlx-exit-flush".into())
        .spawn(move || wait_and_exit(read_fd))?;
    for signal in SIGNALS {
        // SAFETY: the handler performs only async-signal-safe operations.
        let previous =
            unsafe { libc::signal(signal, on_signal as *const () as libc::sighandler_t) };
        if previous == libc::SIG_ERR {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

fn wait_and_exit(read_fd: libc::c_int) {
    let mut byte = 0u8;
    loop {
        let n = unsafe { libc::read(read_fd, (&mut byte as *mut u8).cast(), 1) };
        if n == 1 {
            break;
        }
        if n < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return;
    }
    let signal = RECEIVED.load(Ordering::Acquire);
    let started = std::time::Instant::now();
    let busy = ironmlx_runtime::core::cache::prefix_save::busy();
    if busy {
        tracing::info!(
            signal,
            "flushing queued prefix-cache writes before exit (press Ctrl-C again to skip)"
        );
    }
    ironmlx_runtime::core::cache::shutdown_process_async_prefix_store_queue();
    if busy {
        tracing::info!(
            elapsed_ms = started.elapsed().as_millis() as u64,
            "prefix-cache writes settled; exiting"
        );
    }
    unsafe {
        libc::signal(signal, libc::SIG_DFL);
        libc::raise(signal);
    }
}
