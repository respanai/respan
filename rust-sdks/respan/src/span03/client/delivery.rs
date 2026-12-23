use super::*;

pub(super) enum Action {
    Continue,
    Reconnect,
    End,
}

impl Session {
    pub(super) fn on_message(
        &self,
        incoming: Option<std::result::Result<Message, tokio_tungstenite::tungstenite::Error>>,
        reconnect: &mut ReconnectController,
        draining: bool,
    ) -> Result<Action> {
        match incoming {
            Some(Ok(Message::Text(txt))) => self.dispatch(&txt, reconnect),
            Some(Ok(Message::Close(frame))) => {
                let code = frame.as_ref().map(|c| c.code.into()).unwrap_or(1005u16);
                match classify_close_code(code) {
                    CloseAction::CleanEnd => Ok(Action::End),
                    CloseAction::Reconnect if draining => Err(SpanError::Transport(format!(
                        "WebSocket closed during drain ({code})"
                    ))),
                    CloseAction::Reconnect => Ok(Action::Reconnect),
                    _ => Err(close_code_to_error(
                        code,
                        frame.map(|c| c.reason.to_string()).unwrap_or_default(),
                    )),
                }
            }
            Some(Ok(_)) => Ok(Action::Continue),
            _ if draining => Err(SpanError::Transport(
                "connection lost during drain".into(),
            )),
            _ => Ok(Action::Reconnect),
        }
    }

    // A send failure can race a buffered result and a fatal peer close.
    // Read only until the close or a fixed deadline, without sending more pongs.
    pub(super) async fn after_write_failure(
        &self,
        ws: &mut WsStream,
        reconnect: &mut ReconnectController,
        draining: bool,
    ) -> Result<bool> {
        let deadline = tokio::time::Instant::now() + FAILED_WRITE_GRACE;
        while tokio::time::Instant::now() < deadline {
            let Ok(incoming) = tokio::time::timeout_at(deadline, ws.next()).await else {
                break;
            };
            match self.on_message(incoming, reconnect, draining)? {
                Action::End => return Ok(false),
                Action::Reconnect => return Ok(true),
                Action::Continue => {}
            }
        }
        if draining {
            return Err(SpanError::Transport(
                "write failed during drain".into(),
            ));
        }
        Ok(true)
    }

    pub(super) fn dispatch(
        &self,
        text: &str,
        reconnect: &mut ReconnectController,
    ) -> Result<Action> {
        let message = ServerMsg::parse(text)?;
        match message {
            ServerMsg::Ack { seq } => {
                self.shared.lock().unwrap().log.replay.apply_server_ack(seq);
                reconnect.server_progress(seq);
            }
            ServerMsg::Dropped { seq, count, reason } => {
                let mut st = self.shared.lock().unwrap();
                if let Some(seq) = seq {
                    if seq < st.log.replay.client_ack() {
                        return Ok(Action::Continue);
                    }
                    st.log.replay.record_result_received(seq);
                    reconnect.client_progress(st.log.replay.client_ack());
                }
                let total = st.dropped_frames.entry(reason).or_default();
                *total = total.saturating_add(count);
            }
            ServerMsg::Result {
                seq,
                client_seq,
                answers,
                error,
                latency_ms,
            } => {
                let answers = answers.unwrap_or_default();
                validate_answers(&answers, &self.question_kinds)?;
                // Reject duplicates before any filter or delivery side effects.
                let t = {
                    let mut st = self.shared.lock().unwrap();
                    if seq < st.log.replay.client_ack() {
                        return Ok(Action::Continue);
                    }
                    // An image resent after a reconnect, answered twice by an older gateway.
                    let is_duplicate = client_seq.is_some_and(|c| !st.log.images.answered(c));
                    let t = st.log.result_time(client_seq.unwrap_or(seq));
                    st.log.replay.record_result_received(seq);
                    reconnect.client_progress(st.log.replay.client_ack());
                    if is_duplicate {
                        return Ok(Action::Continue);
                    }
                    t
                };
                let frame = FrameResult {
                    seq,
                    client_seq,
                    t,
                    answers,
                    error: error.map(|e| match e {
                        serde_json::Value::String(s) => s,
                        other => other.to_string(),
                    }),
                    latency_ms,
                };
                let emitted = self.engine.lock().unwrap().process_frame(&frame);
                for ev in emitted {
                    self.events
                        .push_preserving(ev, |e| matches!(e, StreamEvent::StateEnded { .. }));
                }
                self.results.push(frame);
            }
            ServerMsg::Error { code, message } => {
                return Err(SpanError::from_server(&code, message))
            }
            ServerMsg::Ended { .. } => return Ok(Action::End),
            ServerMsg::Unknown { .. } => {}
        }
        Ok(Action::Continue)
    }
}
pub(super) fn validate_answers(
    answers: &[crate::span03::protocol::Answer],
    question_kinds: &BTreeMap<String, Kind>,
) -> Result<()> {
    for ans in answers {
        if !ans.confidence.is_finite() {
            return Err(SpanError::Protocol(format!(
                "non-finite confidence for question '{}'",
                ans.question
            )));
        }
        if let Some(expected_kind) = question_kinds.get(&ans.question) {
            if !ans.value.matches_kind(expected_kind) {
                return Err(SpanError::Protocol(format!(
                    "answer value type mismatch for question '{}'",
                    ans.question
                )));
            }
        }
    }
    Ok(())
}
