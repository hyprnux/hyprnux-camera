//! U3: the media graph's lock is exclusive and never waits.

use std::path::Path;

use hyprnux_camera_stack_uapi::{GraphLock, LockOutcome, UapiError};

/// A second taker on the same file is told `Busy`; dropping the first lock
/// frees it; a missing file is refused, not created.
#[test]
fn a_held_lock_is_busy_until_dropped() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("graph-lock-{}.lock", std::process::id()));
    std::fs::write(&path, b"").unwrap();
    let LockOutcome::Taken(first) = GraphLock::try_take(&path).unwrap() else {
        panic!("the first taker must get the lock");
    };
    assert!(matches!(
        GraphLock::try_take(&path).unwrap(),
        LockOutcome::Busy
    ));
    drop(first);
    assert!(matches!(
        GraphLock::try_take(&path).unwrap(),
        LockOutcome::Taken(_)
    ));
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(
        GraphLock::try_take(&path),
        Err(UapiError::LockOpen { .. })
    ));
}
