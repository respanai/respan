use super::*;

struct Hold {
    deadline: Instant,
    delay: Duration,
    client_ack: u64,
    server_ack: u64,
}

pub(super) struct ReconnectController {
    hold: Option<Hold>,
    attached: Option<Instant>,
}

impl ReconnectController {
    pub(super) fn new() -> Self {
        Self {
            hold: None,
            attached: Some(Instant::now()),
        }
    }
    pub(super) fn server_progress(&mut self, seq: u64) {
        if self.hold.as_ref().is_some_and(|h| seq > h.server_ack) {
            self.hold = None;
        }
    }
    pub(super) fn client_progress(&mut self, seq: u64) {
        if self.hold.as_ref().is_some_and(|h| seq > h.client_ack) {
            self.hold = None;
        }
    }

    // A short-lived connection without forward progress shares the previous deadline.
    fn begin(&mut self, state: &mut SharedState, duration: Duration) -> Result<()> {
        if self
            .attached
            .take()
            .is_some_and(|start| start.elapsed() >= duration)
        {
            self.hold = None;
        }
        if self.hold.is_none() {
            let deadline = Instant::now()
                .checked_add(duration)
                .ok_or_else(|| SpanError::Protocol("hold_seconds out of range".into()))?;
            self.hold = Some(Hold {
                deadline,
                delay: Duration::from_millis(200),
                client_ack: state.log.replay.client_ack(),
                server_ack: state.log.replay.server_ack(),
            });
        }
        if state.state != StreamState::Closing && !state.state.is_terminal() {
            state.state = StreamState::Reconnecting;
        }
        Ok(())
    }

    pub(super) async fn resume(
        &mut self,
        created: &CreateStreamResponse,
        session: &Session,
        image_write_failed: bool,
    ) -> Result<Option<WsStream>> {
        let shared = &session.shared;
        let duration = Duration::try_from_secs_f64(if created.hold_seconds == 0.0 {
            1.0
        } else {
            created.hold_seconds
        })
        .map_err(|_| SpanError::Protocol("hold_seconds out of range".into()))?;
        self.begin(&mut shared.lock().unwrap(), duration)?;
        'retry: while let Some(hold) = &mut self.hold {
            let deadline = hold.deadline;
            tokio::time::sleep(
                hold.delay
                    .min(deadline.saturating_duration_since(Instant::now())),
            )
            .await;
            if Instant::now() >= deadline {
                break;
            }
            hold.delay = (hold.delay * 2).min(Duration::from_secs(3));
            let (client_ack, image) = {
                let log = &shared.lock().unwrap().log;
                // An image stream always names its base, 0 included: the gateway then
                // knows the images that follow may be ones it already received.
                let image = log.images.image_base().map(|base| (base, log.elapsed_ms()));
                (log.replay.client_ack(), image)
            };
            let url = build_ws_attach_url(&created.ws_url, &created.token, session.res, client_ack, image)?;

            let (mut ws, seq) = match connect_and_await_ack(url.as_str(), deadline, true).await {
                Ok(Some(pair)) => pair,
                Ok(None) => return Ok(None),
                Err(SpanError::Closed) => {
                    if shared.lock().unwrap().log.has_pending(image_write_failed) {
                        return Err(SpanError::Transport(
                            "closed with undelivered frames".into(),
                        ));
                    }
                    return Ok(None);
                }
                Err(SpanError::Transport(_)) => continue,
                Err(SpanError::Api {
                    status: Some(status),
                    ..
                }) if HTTP_RETRY_STATUSES.contains(&status) => continue,
                Err(err) => return Err(err),
            };
            let (frames, images) = {
                let log = &mut shared.lock().unwrap().log;
                (log.replay.resume(seq)?, log.images.unanswered())
            };
            // VP9 frames from the ack, then the images from the image_base the attach named:
            // the gateway skips the ones it already received.
            let replay = frames
                .into_iter()
                .map(|frame| pack_vp9(frame.seq, &frame.vp9, frame.t_ms))
                .chain(images);
            for encoded in replay {
                if !matches!(
                    tokio::time::timeout(
                        deadline
                            .saturating_duration_since(Instant::now())
                            .min(WRITE_TIMEOUT),
                        ws.send(Message::Binary(encoded.into()))
                    )
                    .await,
                    Ok(Ok(()))
                ) {
                    if session.after_write_failure(&mut ws, self, false).await? {
                        self.begin(&mut shared.lock().unwrap(), duration)?;
                        continue 'retry;
                    }
                    if shared.lock().unwrap().log.has_pending(image_write_failed) {
                        return Err(SpanError::Transport(
                            "closed with undelivered frames".into(),
                        ));
                    }
                    return Ok(None);
                }
            }
            self.attached = Some(Instant::now());
            self.server_progress(seq);
            let mut st = shared.lock().unwrap();
            if st.state == StreamState::Reconnecting {
                st.state = StreamState::Open;
            }
            return Ok(Some(ws));
        }
        Err(SpanError::Transport(
            "failed to reconnect within hold_seconds".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_ack_does_not_renew_hold() {
        let mut reconnect = ReconnectController::new();
        let deadline = Instant::now() + Duration::from_secs(1);
        for server_advances in [true, false] {
            reconnect.hold = Some(Hold {
                deadline,
                delay: Duration::from_millis(200),
                client_ack: 2,
                server_ack: 4,
            });
            reconnect.server_progress(4);
            reconnect.client_progress(1);
            assert_eq!(reconnect.hold.as_ref().unwrap().deadline, deadline);
            if server_advances {
                reconnect.server_progress(5);
            } else {
                reconnect.client_progress(3);
            }
            assert!(reconnect.hold.is_none());
        }
    }
}
