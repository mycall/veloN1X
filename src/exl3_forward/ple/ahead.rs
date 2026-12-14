//! Owned by a single prefill range, never by the reusable GPU scratch.
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
use std::thread::JoinHandle;

type Histories = Arc<[[i32; 3]]>;

#[derive(Default)]
pub(crate) struct PleAhead {
    next: Option<Histories>,
    ready: Option<Gather>,
}

struct Gather {
    histories: Histories,
    stop: Arc<AtomicBool>,
    worker: JoinHandle<Option<Vec<u16>>>,
}

impl Drop for PleAhead {
    fn drop(&mut self) {
        if let Some(job) = &self.ready {
            job.stop.store(true, Ordering::Relaxed);
        }
    }
}

impl PleAhead {
    pub(crate) fn plan(&mut self, window: &[u32]) {
        self.next = Some(window.windows(3).map(|w| [w[0] as i32, w[1] as i32, w[2] as i32]).collect());
    }

    pub(crate) fn planned(&self) -> bool { self.next.is_some() }

    pub(crate) fn start(&mut self, read: impl FnOnce(&[[i32; 3]], &AtomicBool) -> Option<Vec<u16>> + Send + 'static) {
        let Some(histories) = self.next.take() else { return };
        let stop = Arc::new(AtomicBool::new(false));
        let (input, cancel) = (histories.clone(), stop.clone());
        let worker = std::thread::Builder::new().name("ple-ahead".into())
            .spawn(move || read(&input, &cancel));
        self.ready = worker.ok().map(|worker| Gather { histories, stop, worker });
    }

    pub(crate) fn consume(&mut self, actual: &[[i32; 3]]) -> Option<Vec<u16>> {
        let job = self.ready.take()?;
        // A changed history invalidates the prediction immediately. Don't
        // wait for those reads before starting the authoritative gather.
        if &*job.histories != actual {
            job.stop.store(true, Ordering::Relaxed);
            return None;
        }
        job.worker.join().ok()?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    #[test]
    fn ordered_handoff_and_failed_read() {
        let mut ahead = PleAhead::default();
        ahead.plan(&[1, 2, 3, 4]);
        assert!(ahead.planned());
        ahead.start(|history, _| {
            assert_eq!(history, [[1, 2, 3], [2, 3, 4]]);
            Some(vec![123])
        });
        ahead.plan(&[3, 4, 5]);
        assert_eq!(ahead.consume(&[[1, 2, 3], [2, 3, 4]]), Some(vec![123]));
        ahead.start(|_, _| None);
        assert_eq!(ahead.consume(&[[3, 4, 5]]), None);
        assert!(!ahead.planned());
    }

    #[test]
    fn changed_prefix_and_range_exit_cancel_without_joining() {
        for mismatch in [true, false] {
            let mut ahead = PleAhead::default();
            ahead.plan(&[1, 2, 3, 4]);
            let (tx, rx) = mpsc::channel();
            ahead.start(move |_, stop| {
                let deadline = Instant::now() + Duration::from_secs(3);
                while !stop.load(Ordering::Relaxed) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
                tx.send(stop.load(Ordering::Relaxed)).unwrap();
                Some(vec![99])
            });
            if mismatch {
                // Only the oldest token differs. The most recent row matches.
                assert_eq!(ahead.consume(&[[9, 2, 3], [2, 3, 4]]), None);
            } else {
                drop(ahead);
            }
            assert!(rx.recv_timeout(Duration::from_secs(4)).unwrap());
        }
    }
}
