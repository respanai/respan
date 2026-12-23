use crate::span03::error::{SpanError, Result};
use std::{collections::VecDeque, sync::Mutex, time::Duration};
use tokio::sync::Notify;

/// The terminal outcome is kept outside the live backlog and shared by all readers.
pub(super) struct BoundedQueue<T> {
    inner: Mutex<QueueInner<T>>,
    notify: Notify,
}

struct QueueInner<T> {
    items: VecDeque<T>,
    capacity: usize,
    closed: bool,
    overflow: bool,
    failure: Option<SpanError>,
}

impl<T> BoundedQueue<T> {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(QueueInner {
                items: VecDeque::with_capacity(capacity.min(64)),
                capacity: capacity.max(1),
                closed: false,
                overflow: false,
                failure: None,
            }),
            notify: Notify::new(),
        }
    }

    pub(super) fn push(&self, item: T) {
        self.enqueue(item, None);
    }

    pub(super) fn push_preserving(&self, item: T, is_critical: fn(&T) -> bool) {
        self.enqueue(item, Some(is_critical));
    }

    fn enqueue(&self, item: T, preserve: Option<fn(&T) -> bool>) {
        let mut inner = self.inner.lock().unwrap();
        if inner.closed {
            return;
        }
        if inner.items.len() >= inner.capacity {
            if let Some(is_critical) = preserve {
                if let Some(pos) = inner
                    .items
                    .iter()
                    .position(|existing| !is_critical(existing))
                {
                    inner.items.remove(pos);
                } else if is_critical(&item) {
                    inner.items.pop_front();
                } else {
                    return;
                }
            } else {
                inner.items.pop_front();
                inner.overflow = true;
            }
        }
        inner.items.push_back(item);
        drop(inner);
        self.notify.notify_one();
    }

    pub(super) fn close(
        &self,
        failure: Option<SpanError>,
        final_items: impl IntoIterator<Item = T>,
    ) {
        let mut inner = self.inner.lock().unwrap();
        if inner.closed {
            return;
        }
        inner.items.extend(final_items);
        inner.failure = failure;
        inner.closed = true;
        drop(inner);
        self.notify.notify_waiters();
    }

    pub(super) async fn receive(&self, timeout: Option<Duration>) -> Result<Option<T>> {
        match timeout {
            Some(Duration::ZERO) => self.recv(true).await,
            Some(duration) => tokio::time::timeout(duration, self.recv(false))
                .await
                .map_err(|_| SpanError::Timeout)?,
            None => self.recv(false).await,
        }
    }

    async fn recv(&self, poll: bool) -> Result<Option<T>> {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            {
                let mut inner = self.inner.lock().unwrap();
                if std::mem::take(&mut inner.overflow) {
                    drop(inner);
                    self.notify.notify_one();
                    return Err(SpanError::ResultOverflow);
                }
                if let Some(item) = inner.items.pop_front() {
                    return Ok(Some(item));
                }
                if inner.closed {
                    return inner.failure.clone().map_or(Ok(None), Err);
                }
                if poll {
                    return Err(SpanError::Timeout);
                }
                notified.as_mut().enable();
            }
            notified.await;
        }
    }
}

#[tokio::test]
async fn result_overflow_precedes_retained_results_and_terminal_failure() {
    let q = BoundedQueue::new(2);
    for i in 0..4 {
        q.push(i);
    }
    q.close(Some(SpanError::Closed), []);
    assert!(matches!(
        q.receive(None).await,
        Err(SpanError::ResultOverflow)
    ));
    assert_eq!(q.receive(None).await.unwrap(), Some(2));
    assert_eq!(q.receive(None).await.unwrap(), Some(3));
    assert!(matches!(q.receive(None).await, Err(SpanError::Closed)));
}

#[tokio::test]
async fn ordinary_items_cannot_evict_terminal_events() {
    let q = BoundedQueue::new(1);
    q.push_preserving("end", |x| *x == "end");
    q.push_preserving("start", |x| *x == "end");
    q.close(Some(SpanError::Closed), ["final"]);
    q.close(None, []);
    assert_eq!(q.receive(None).await.unwrap(), Some("end"));
    assert_eq!(q.receive(None).await.unwrap(), Some("final"));
    q.push_preserving("end", |x| *x == "end");
    assert!(matches!(q.receive(None).await, Err(SpanError::Closed)));
}
