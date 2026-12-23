use std::collections::BTreeMap;
use std::process::Command;
use std::time::Duration;

#[path = "../support/mock.rs"]
mod mock;
use crate::span03::fixtures;
use crate::span03::{
    parse_vp9_header,
    replay_buffer::ReplayBuffer,
    vp9::{decode_v2_frame, encode_v2_frame},
    Answer, DebounceSpec, FilterEngine, FilterOptions, FrameResult, Kind, SpanClient,
    Question, StreamConfig, StreamEvent, Value,
};
use fixtures::{synthetic_vp9_delta, synthetic_vp9_keyframe};
use mock::{MockV2Options, MockV2Server};

#[test]
fn base_url_precedence() {
    // Set the environment only in child processes, never in the parallel test runner.
    if let Ok(expected) = std::env::var("RESPAN_TEST_EXPECTED_URL") {
        for explicit in [None, Some(""), Some("   ")] {
            let client = SpanClient::new("test-key", explicit).unwrap();
            assert_eq!(client.base_url(), expected);
        }
        let client = SpanClient::new("test-key", Some(" https://custom.example/ ")).unwrap();
        assert_eq!(client.base_url(), "https://custom.example");
        return;
    }
    for (env, expected) in [
        (None, "https://gateway.respan.ai"),
        (Some("  "), "https://gateway.respan.ai"),
        (
            Some(" https://proxy.example/base/// "),
            "https://proxy.example/base",
        ),
    ] {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "integration_v2::base_url_precedence"])
            .env_remove("RESPAN_GATEWAY_URL")
            .env("SPAN03_BASE_URL", "https://legacy.example")
            .env("RESPAN_TEST_EXPECTED_URL", expected);
        if let Some(value) = env {
            cmd.env("RESPAN_GATEWAY_URL", value);
        }
        assert!(cmd.status().unwrap().success());
    }
}

#[test]
fn parses_real_ffmpeg_libvpx_vp9_frames() {
    // Generate 1 second of 5fps 64x64 VP9 in IVF container using local ffmpeg.
    let output = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=5",
            "-t",
            "1",
            "-c:v",
            "libvpx-vp9",
            "-g",
            "5",
            "-keyint_min",
            "5",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-f",
            "ivf",
            "-",
        ])
        .output();

    let Ok(out) = output else {
        // ffmpeg not installed in environment; synthetic parser tests still run below.
        return;
    };
    assert!(
        out.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ivf = out.stdout;
    assert!(
        ivf.len() > 32 && &ivf[0..4] == b"DKIF",
        "invalid IVF header"
    );

    let mut pos = 32usize;
    let mut frames: Vec<Vec<u8>> = Vec::new();
    while pos + 12 <= ivf.len() {
        let size = u32::from_le_bytes(ivf[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 12;
        if pos + size > ivf.len() {
            break;
        }
        frames.push(ivf[pos..pos + size].to_vec());
        pos += size;
    }
    assert!(
        frames.len() >= 3,
        "expected >=3 VP9 frames, got {}",
        frames.len()
    );

    let first = parse_vp9_header(&frames[0]).expect("parse real VP9 keyframe");
    assert!(first.is_keyframe, "frame 0 must be a real VP9 keyframe");
    assert_eq!(first.width, Some(64));
    assert_eq!(first.height, Some(64));

    let second = parse_vp9_header(&frames[1]).expect("parse real VP9 delta frame");
    assert!(!second.is_keyframe, "frame 1 should be a VP9 delta frame");
}

#[test]
fn v2_frame_encoding_and_replay_buffer_keyframe_alignment() {
    let kf = synthetic_vp9_keyframe(640, 360, &[1, 2, 3]);
    let delta = synthetic_vp9_delta(&[4, 5]);

    let encoded = encode_v2_frame(42, &kf).unwrap();
    let crate::span03::V2Frame {
        seq, vp9: payload, ..
    } = decode_v2_frame(&encoded).unwrap();
    assert_eq!(seq, 42);
    assert_eq!(payload, kf.as_slice());

    let mut buf = ReplayBuffer::with_defaults();
    // Reject non-keyframe at seq 0.
    assert!(buf.push(delta.clone()).is_err());

    // Push GOP 0: [0(K), 1(D), 2(D)] and GOP 1: [3(K), 4(D)].
    assert_eq!(buf.push(kf.clone()).unwrap(), 0);
    assert_eq!(buf.push(delta.clone()).unwrap(), 1);
    assert_eq!(buf.push(delta.clone()).unwrap(), 2);
    assert_eq!(buf.push(kf.clone()).unwrap(), 3);
    assert_eq!(buf.push(delta.clone()).unwrap(), 4);

    // Asking for replay from seq=2 snaps back to keyframe seq=0!
    let replay_from_2: Vec<u64> = buf.frames_from(2).into_iter().map(|f| f.seq).collect();
    assert_eq!(replay_from_2, vec![0, 1, 2, 3, 4]);

    // Server ack at seq=3 trims GOP 0 cleanly.
    buf.apply_server_ack(3);
    assert_eq!(buf.len(), 2);
    let replay_from_4: Vec<u64> = buf.frames_from(4).into_iter().map(|f| f.seq).collect();
    assert_eq!(replay_from_4, vec![3, 4]);
}

#[test]
fn filter_engine_all_eight_canonical_filters() {
    let questions = vec![
        Question {
            id: "door".to_string(),
            text: "is the door open?".to_string(),
            kind: Kind::YesNo,
        },
        Question {
            id: "spill".to_string(),
            text: "did a spill happen?".to_string(),
            kind: Kind::Moment,
        },
        Question {
            id: "people".to_string(),
            text: "how many people?".to_string(),
            kind: Kind::Count,
        },
    ];
    let mut filters = BTreeMap::new();
    filters.insert(
        "door".to_string(),
        FilterOptions {
            debounce: Some(DebounceSpec::Pair(0.4, 0.6)),
            hysteresis: Some((0.75, 0.35)),
            timeout: Some(2.0),
            min_conf: Some(0.5),
            ..Default::default()
        },
    );
    filters.insert(
        "spill".to_string(),
        FilterOptions {
            throttle: Some(1.0),
            min_conf: Some(0.6),
            ..Default::default()
        },
    );
    filters.insert(
        "people".to_string(),
        FilterOptions {
            window: Some(1.0),
            deadband: Some(0.5),
            integer: Some(true),
            min_conf: Some(0.5),
            ..Default::default()
        },
    );

    let mut engine = FilterEngine::new(&questions, &filters).unwrap();

    // Frame at t=0.0: door=false (initial false -> no event), people=2.0 -> CountChanged(2.0)
    let ev0 = engine.process_frame(&FrameResult {
        client_seq: None,
        seq: 0,
        t: 0.0,
        answers: vec![
            Answer {
                question: "door".into(),
                value: Value::YesNo(false),
                confidence: 0.9,
                heatmap: None,
            },
            Answer {
                question: "people".into(),
                value: Value::Count(2.0),
                confidence: 0.9,
                heatmap: None,
            },
        ],
        error: None,
        latency_ms: 10.0,
    });
    assert_eq!(ev0.len(), 1);
    assert!(matches!(ev0[0], StreamEvent::CountChanged { value, .. } if value == 2.0));

    // Frame at t=0.2 & t=0.6: door=true confirmed after 0.4s debounce; spill fires once and throttles within 1.0s.
    let ev1 = engine.process_frame(&FrameResult {
        client_seq: None,
        seq: 1,
        t: 0.2,
        answers: vec![
            Answer {
                question: "door".into(),
                value: Value::YesNo(true),
                confidence: 0.9,
                heatmap: None,
            },
            Answer {
                question: "spill".into(),
                value: Value::Moment(true),
                confidence: 0.9,
                heatmap: None,
            },
        ],
        error: None,
        latency_ms: 10.0,
    });
    assert_eq!(ev1.len(), 1);
    assert!(matches!(ev1[0], StreamEvent::EventFired { ref name, .. } if name == "spill"));

    let ev2 = engine.process_frame(&FrameResult {
        client_seq: None,
        seq: 2,
        t: 0.6,
        answers: vec![
            Answer {
                question: "door".into(),
                value: Value::YesNo(true),
                confidence: 0.95,
                heatmap: None,
            },
            Answer {
                question: "spill".into(),
                value: Value::Moment(true),
                confidence: 0.95,
                heatmap: None,
            },
        ],
        error: None,
        latency_ms: 10.0,
    });
    // spill is throttled (0.4s < 1.0s), door becomes active!
    assert_eq!(ev2.len(), 1);
    assert!(matches!(ev2[0], StreamEvent::StateStarted { ref name, .. } if name == "door"));
    assert_eq!(engine.values()["door"], serde_json::json!(true));
    assert!(engine.timeline_text().contains("START  door=true"));

    let final_evs = engine.finish("stream_ended");
    assert_eq!(final_evs.len(), 1);
    assert!(matches!(final_evs[0], StreamEvent::StateEnded { ref name, .. } if name == "door"));
}

#[tokio::test]
async fn rejects_positional_answers_before_ack() {
    let server = MockV2Server::start(MockV2Options {
        raw_result: Some(
            r#"{"type":"result","seq":0,"answers":[["door",{"yes_no":true},0.9,null]]}"#,
        ),
        ..Default::default()
    })
    .await
    .unwrap();
    let client = SpanClient::new("test-key", Some(&server.base_url())).unwrap();
    let config = StreamConfig {
        questions: vec![Question {
            id: "door".into(),
            text: "open?".into(),
            kind: Kind::YesNo,
        }],
        ..Default::default()
    };
    let stream = client.connect(config, BTreeMap::new()).await.unwrap();
    stream
        .send_vp9_at(synthetic_vp9_keyframe(640, 360, &[1]), 0)
        .unwrap();
    let result = stream.receive_result(Some(Duration::from_secs(2))).await;
    let _ = stream.close().await;
    assert!(
        matches!(result, Err(crate::span03::SpanError::Protocol(_))),
        "{result:?}"
    );
    assert_eq!(stream.client_ack(), 0);
}

#[tokio::test]
async fn live_v2_stream_end_to_end_all_question_kinds() {
    let server = MockV2Server::start(MockV2Options::default()).await.unwrap();
    let client = SpanClient::new("test-key", Some(&server.base_url())).unwrap();

    let config = StreamConfig {
        model: "span-03".to_string(),
        res: 640,
        questions: vec![
            Question {
                id: "door".into(),
                text: "is the door open?".into(),
                kind: Kind::YesNo,
            },
            Question {
                id: "people".into(),
                text: "how many people?".into(),
                kind: Kind::Count,
            },
            Question {
                id: "light".into(),
                text: "what color is the light?".into(),
                kind: Kind::Choice(vec!["red".into(), "green".into()]),
            },
            Question {
                id: "spill".into(),
                text: "did a spill happen?".into(),
                kind: Kind::Moment,
            },
            Question {
                id: "hands".into(),
                text: "where are the hands?".into(),
                kind: Kind::Points { heatmap: true },
            },
            Question {
                id: "boxes".into(),
                text: "where are the boxes?".into(),
                kind: Kind::Boxes { heatmap: true },
            },
        ],
        answers_per_s: Default::default(),
        metadata: BTreeMap::new(),
    };

    let mut filters = BTreeMap::new();
    filters.insert(
        "door".to_string(),
        FilterOptions {
            debounce: Some(DebounceSpec::Scalar(0.2)),
            ..Default::default()
        },
    );

    filters.insert("spill".into(), FilterOptions::default());
    let stream = client.connect(config, filters).await.unwrap();
    assert!(stream.stream_id().starts_with("str_mock_"));

    let kf = synthetic_vp9_keyframe(640, 360, &[1, 2, 3]);
    let delta = synthetic_vp9_delta(&[4, 5, 6]);

    assert_eq!(stream.send_vp9_at(kf, 0).unwrap(), 0);
    assert_eq!(stream.send_vp9_at(delta.clone(), 225).unwrap(), 1);
    assert!(stream.send_vp9_at(delta.clone(), 225).is_err());
    assert!(stream.send_vp9_at(delta.clone(), 224).is_err());
    assert_eq!(stream.send_vp9_at(delta, 450).unwrap(), 2);

    let mut results = Vec::new();
    for _ in 0..3 {
        let r = stream
            .receive_result(Some(Duration::from_secs(3)))
            .await
            .unwrap()
            .expect("expected result");
        results.push(r);
    }
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].seq, 0);
    assert_eq!(results[2].seq, 2);
    assert_eq!(results[2].t, 0.45);
    assert_eq!(results[0].answers.len(), 6);
    assert!(results[0]
        .answers
        .iter()
        .any(|a| a.question == "hands" && a.heatmap.as_ref().map(|h| h.cells.len()) == Some(4)));

    // Verify GET /v1/streams/{id}
    let status = client.get_stream(stream.stream_id()).await.unwrap();
    assert_eq!(status.last_seq_in, Some(2));
    assert_eq!(status.last_result_out, Some(2));

    // Verify filtered stream.values & events
    assert_eq!(stream.values().len(), 2);
    assert_eq!(stream.values()["door"], serde_json::json!(true));
    assert!(stream.timeline_text().contains("START  door=true"));
    assert!(stream.timeline_text().contains("FIRED  spill"));

    stream.close().await.unwrap();
    server.stop();
}

#[tokio::test]
async fn live_v2_stream_auto_reconnects_and_replays_from_keyframe() {
    // Force server to close with 1011 right after seq 2; client must reconnect
    // and replay from keyframe seq 0, then continue seamlessly to seq 3!
    let server = MockV2Server::start(MockV2Options {
        drop_once_after_seq: Some(2),
        reconnect_ack_seq: 0,
        ..Default::default()
    })
    .await
    .unwrap();
    let client = SpanClient::new("test-key", Some(&server.base_url())).unwrap();
    let config = StreamConfig {
        model: "span-03".to_string(),
        res: 640,
        questions: vec![Question {
            id: "door".into(),
            text: "is the door open?".into(),
            kind: Kind::YesNo,
        }],
        answers_per_s: Default::default(),
        metadata: BTreeMap::new(),
    };

    let stream = client.connect(config, BTreeMap::new()).await.unwrap();
    let sid = stream.stream_id().to_string();
    let kf = synthetic_vp9_keyframe(640, 360, &[1]);
    let delta = synthetic_vp9_delta(&[2]);

    stream.send_vp9(kf.clone()).unwrap(); // seq 0
    let r0 = stream
        .receive_result(Some(Duration::from_secs(3)))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(r0.seq, 0);

    stream.send_vp9(delta.clone()).unwrap(); // seq 1
    let r1 = stream
        .receive_result(Some(Duration::from_secs(3)))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(r1.seq, 1);

    // seq 2 triggers server close 1011 before emitting result 2.
    stream.send_vp9(delta).unwrap(); // seq 2
                                     // Client automatically reconnects, replays [0, 1, 2], and gets result 2!
    let r2 = stream
        .receive_result(Some(Duration::from_secs(5)))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(r2.seq, 2);

    // Server saw replay starting from keyframe seq 0!
    let seen = server.received_seqs(&sid);
    assert!(
        seen.len() >= 6 && seen[3] == 0,
        "expected reconnect replay from keyframe 0, got {seen:?}"
    );

    stream.close().await.unwrap();
    server.stop();
}

#[tokio::test]
async fn h4_frames_sent_during_reconnect_are_not_duplicated() {
    let server = MockV2Server::start(MockV2Options {
        drop_once_after_seq: Some(1),
        reconnect_ack_seq: 0,
        ..Default::default()
    })
    .await
    .unwrap();
    let client = SpanClient::new("test-key", Some(&server.base_url())).unwrap();
    let config = StreamConfig {
        model: "span-03".to_string(),
        res: 640,
        questions: vec![Question {
            id: "door".into(),
            text: "is the door open?".into(),
            kind: Kind::YesNo,
        }],
        answers_per_s: Default::default(),
        metadata: BTreeMap::new(),
    };

    let stream = client.connect(config, BTreeMap::new()).await.unwrap();
    let sid = stream.stream_id().to_string();
    let kf = synthetic_vp9_keyframe(640, 360, &[1]);
    let delta = synthetic_vp9_delta(&[2]);

    stream.send_vp9(kf).unwrap(); // seq 0
    assert_eq!(
        stream
            .receive_result(Some(Duration::from_secs(3)))
            .await
            .unwrap()
            .unwrap()
            .seq,
        0
    );

    // Trigger 1011 drop at seq 1, and immediately queue seq 2 & seq 3 while reconnecting!
    stream.send_vp9(delta.clone()).unwrap(); // seq 1
    tokio::time::sleep(Duration::from_millis(20)).await;
    stream.send_vp9(delta.clone()).unwrap(); // seq 2 (sent during reconnect!)
    stream.send_vp9(delta).unwrap(); // seq 3 (sent during reconnect!)

    let mut got = Vec::new();
    for _ in 0..3 {
        let r = stream
            .receive_result(Some(Duration::from_secs(5)))
            .await
            .unwrap()
            .expect("expected result");
        got.push(r.seq);
    }
    assert_eq!(
        got,
        vec![1, 2, 3],
        "results must be strictly monotonic with zero duplicates"
    );

    // Verify server never received seq 2 or 3 twice after reconnect replay!
    let seen = server.received_seqs(&sid);
    let count_2 = seen.iter().filter(|&&s| s == 2).count();
    let count_3 = seen.iter().filter(|&&s| s == 3).count();
    assert_eq!(count_2, 1, "seq 2 must be sent once, server saw {seen:?}");
    assert_eq!(count_3, 1, "seq 3 must be sent once, server saw {seen:?}");

    stream.close().await.unwrap();
    server.stop();
}

#[tokio::test]
async fn h5_permanent_close_4001_on_reconnect_fails_immediately() {
    let server = MockV2Server::start(MockV2Options {
        drop_once_after_seq: Some(0),
        reconnect_ack_seq: 0,
        close_on_reconnect_code: Some(4001),
        ..Default::default()
    })
    .await
    .unwrap();
    let client = SpanClient::new("test-key", Some(&server.base_url())).unwrap();
    let config = StreamConfig {
        model: "span-03".to_string(),
        res: 640,
        questions: vec![Question {
            id: "door".into(),
            text: "is the door open?".into(),
            kind: Kind::YesNo,
        }],
        answers_per_s: Default::default(),
        metadata: BTreeMap::new(),
    };

    let stream = client.connect(config, BTreeMap::new()).await.unwrap();
    let kf = synthetic_vp9_keyframe(640, 360, &[1]);
    stream.send_vp9(kf).unwrap(); // seq 0 -> triggers 1011, then reconnect gets 4001!

    let err = stream
        .receive_result(Some(Duration::from_secs(3)))
        .await
        .expect_err("4001 on reconnect must fail fatally instead of looping forever");
    assert!(
        err.to_string().contains("4001")
            || err.to_string().contains("auth")
            || err.to_string().contains("permanent"),
        "unexpected error: {err}"
    );

    stream.close().await.unwrap();
    server.stop();
}

#[tokio::test]
async fn n3_create_stream_idempotency_key_and_safe_retry_policy() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_http_script(
        responses: Vec<(u16, String)>,
    ) -> (String, Arc<AtomicUsize>, Arc<Mutex<Vec<Option<String>>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let count = Arc::new(AtomicUsize::new(0));
        let keys: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let count_bg = Arc::clone(&count);
        let keys_bg = Arc::clone(&keys);

        tokio::spawn(async move {
            for (status, body) in responses {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let text = String::from_utf8_lossy(&buf[..n]);
                let mut idem = None;
                for line in text.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("idempotency-key") {
                            idem = Some(v.trim().to_string());
                        }
                    }
                }
                count_bg.fetch_add(1, Ordering::SeqCst);
                keys_bg.lock().unwrap().push(idem);

                let resp = format!(
                    "HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        (format!("http://{addr}"), count, keys)
    }

    let cfg = StreamConfig {
        model: "span-03".to_string(),
        res: 640,
        questions: vec![Question {
            id: "door".into(),
            text: "is the door open?".into(),
            kind: Kind::YesNo,
        }],
        answers_per_s: Default::default(),
        metadata: BTreeMap::new(),
    };

    // 1. Retries 429 and 503 with the SAME non-empty Idempotency-Key and succeeds on 3rd attempt.
    let ok_body = serde_json::json!({
        "id": "str_idem_1",
        "ws_url": "ws://127.0.0.1:1/ws",
        "token": "tok_1",
        "hold_seconds": 60
    })
    .to_string();
    let (base_ok, attempts_ok, keys_ok) = spawn_http_script(vec![
        (429, r#"{"error":"rate_limited","message":"busy"}"#.into()),
        (503, r#"{"error":"unavailable","message":"warming"}"#.into()),
        (201, ok_body),
    ])
    .await;
    let client_ok = SpanClient::new("test-key", Some(&base_ok)).unwrap();
    let created = client_ok.create_stream(&cfg).await.unwrap();
    assert_eq!(created.id, "str_idem_1");
    assert_eq!(attempts_ok.load(Ordering::SeqCst), 3);
    let captured_keys = keys_ok.lock().unwrap().clone();
    assert_eq!(captured_keys.len(), 3);
    let first_key = captured_keys[0]
        .as_deref()
        .expect("POST /v1/streams must send Idempotency-Key");
    assert!(!first_key.is_empty());
    assert!(captured_keys
        .iter()
        .all(|k| k.as_deref() == Some(first_key)));

    // 2. Never retries 500, 502, or 504 on POST /v1/streams.
    for status in [500u16, 502, 504] {
        let (base_err, attempts_err, _) = spawn_http_script(vec![
            (
                status,
                r#"{"error":"server_error","message":"boom"}"#.into(),
            ),
            (201, "{}".into()),
        ])
        .await;
        let client_err = SpanClient::new("test-key", Some(&base_err)).unwrap();
        let err = client_err
            .create_stream(&cfg)
            .await
            .expect_err("500/502/504 must fail without retrying POST /v1/streams");
        assert!(
            err.to_string().contains("boom") || err.to_string().contains(&status.to_string()),
            "unexpected error for {status}: {err}"
        );
        assert_eq!(
            attempts_err.load(Ordering::SeqCst),
            1,
            "POST /v1/streams must NOT retry HTTP {status}"
        );
    }
}

#[tokio::test]
async fn n4_n7_n12_idle_second_drop_unknown_server_msgs_and_single_delete() {
    use futures_util::{SinkExt, StreamExt};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
    use tokio_tungstenite::tungstenite::protocol::CloseFrame;
    use tokio_tungstenite::tungstenite::Message;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let ws_attaches = Arc::new(AtomicUsize::new(0));
    let ws_attaches_bg = Arc::clone(&ws_attaches);
    let delete_count = Arc::new(AtomicUsize::new(0));
    let delete_count_bg = Arc::clone(&delete_count);

    let srv_handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let attaches = Arc::clone(&ws_attaches_bg);
            let deletes = Arc::clone(&delete_count_bg);
            tokio::spawn(async move {
                let mut peek = [0u8; 1024];
                let Ok(n) = socket.peek(&mut peek).await else {
                    return;
                };
                let head = String::from_utf8_lossy(&peek[..n]).to_ascii_lowercase();
                if head.contains("upgrade: websocket") {
                    let Ok(mut ws) = tokio_tungstenite::accept_async(socket).await else {
                        return;
                    };
                    let attach_num = attaches.fetch_add(1, Ordering::SeqCst) + 1;
                    // also send an unknown server message before initial ack on attach 1.
                    if attach_num == 1 {
                        let _ = ws
                            .send(Message::Text(r#"{"type":"status","state":"ready"}"#.into()))
                            .await;
                    }
                    let _ = ws
                        .send(Message::Text(r#"{"type":"ack","seq":0}"#.into()))
                        .await;

                    if attach_num == 1 {
                        // First drop quickly after open.
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        let _ = ws
                            .close(Some(CloseFrame {
                                code: CloseCode::Error,
                                reason: "first drop".into(),
                            }))
                            .await;
                        return;
                    }
                    if attach_num == 2 {
                        // Stay healthy and idle for > hold_seconds (1s), then drop a second time.
                        tokio::time::sleep(Duration::from_millis(1200)).await;
                        let _ = ws
                            .close(Some(CloseFrame {
                                code: CloseCode::Error,
                                reason: "second drop after idle hold window".into(),
                            }))
                            .await;
                        return;
                    }
                    // Third attach: send unknown "stats" message, then answer the incoming frame.
                    let _ = ws
                        .send(Message::Text(
                            r#"{"type":"stats","fps":5.0,"gpu_util":0.42}"#.into(),
                        ))
                        .await;
                    while let Some(Ok(msg)) = ws.next().await {
                        match msg {
                            Message::Binary(data) => {
                                if let Ok(crate::span03::V2Frame { seq, .. }) = decode_v2_frame(&data) {
                                    let res = serde_json::json!({
                                        "type": "result",
                                        "seq": seq,
                                        "answers": [{
                                            "question": "door",
                                            "value": {"yes_no": true},
                                            "confidence": 0.95
                                        }],
                                        "latency_ms": 5.0
                                    })
                                    .to_string();
                                    let _ = ws.send(Message::Text(res.into())).await;
                                }
                            }
                            Message::Text(txt) if txt.contains("\"end\"") => {
                                let _ = ws
                                    .send(Message::Text(
                                        r#"{"type":"ended","reason":"client_ended","duration_s":1.0}"#
                                            .into(),
                                    ))
                                    .await;
                                let _ = ws.close(None).await;
                                return;
                            }
                            Message::Close(_) => return,
                            _ => {}
                        }
                    }
                } else {
                    let mut buf = vec![0u8; 4096];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req.lines().next().unwrap_or("");
                    if first_line.starts_with("POST /v1/streams") {
                        let body = serde_json::json!({
                            "id": "str_idle_n4",
                            "ws_url": format!("ws://{addr}/v1/streams/str_idle_n4/ws"),
                            "token": "tok_n4",
                            "hold_seconds": 1
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = socket.write_all(resp.as_bytes()).await;
                    } else if first_line.starts_with("DELETE /v1/streams/") {
                        deletes.fetch_add(1, Ordering::SeqCst);
                        // return 503 on DELETE to verify close() makes only ONE best-effort attempt.
                        let body = r#"{"error":"unavailable","message":"busy"}"#;
                        let resp = format!(
                            "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = socket.write_all(resp.as_bytes()).await;
                    }
                }
            });
        }
    });

    let client = SpanClient::new("test-key", Some(&format!("http://{addr}"))).unwrap();
    let cfg = StreamConfig {
        model: "span-03".to_string(),
        res: 640,
        questions: vec![Question {
            id: "door".into(),
            text: "is the door open?".into(),
            kind: Kind::YesNo,
        }],
        answers_per_s: Default::default(),
        metadata: BTreeMap::new(),
    };

    let stream = client.connect(cfg, BTreeMap::new()).await.unwrap();

    // Wait for attach 1 -> drop -> attach 2 -> idle 1.2s (> hold_seconds=1) -> drop -> attach 3.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
    while ws_attaches.load(Ordering::SeqCst) < 3 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(
        ws_attaches.load(Ordering::SeqCst),
        3,
        "idle stream must recover on second drop after staying healthy >= hold_seconds"
    );

    // Send a keyframe after attach 3 (which also sent an unknown "stats" message) and verify result arrives.
    let kf = synthetic_vp9_keyframe(640, 360, &[1, 2, 3]);
    stream.send_vp9(kf).unwrap();
    let res = stream
        .receive_result(Some(Duration::from_secs(3)))
        .await
        .expect("unknown stats message and second idle drop must not fail stream")
        .expect("expected frame result 0");
    assert_eq!(res.seq, 0);

    stream.close().await.unwrap();
    assert_eq!(
        delete_count.load(Ordering::SeqCst),
        1,
        "close() DELETE must be single best-effort attempt with no retry loop"
    );
    srv_handle.abort();
}

async fn rejected_reconnect(
    status: u16,
    stall_on_ping: bool,
    hold_seconds: Option<u64>,
) -> crate::span03::SpanError {
    let server = MockV2Server::start(MockV2Options {
        drop_once_after_seq: (!stall_on_ping).then_some(0),
        hold_seconds,
        reject_reconnect: Some(status),
        stall_on_ping,
        ..Default::default()
    })
    .await
    .unwrap();
    let client = SpanClient::new("test-key", Some(&server.base_url())).unwrap();
    let config = StreamConfig {
        model: "span-03".to_string(),
        res: 640,
        questions: vec![Question {
            id: "door".into(),
            text: "is the door open?".into(),
            kind: Kind::YesNo,
        }],
        answers_per_s: Default::default(),
        metadata: BTreeMap::new(),
    };

    let stream = client.connect(config, BTreeMap::new()).await.unwrap();

    if stall_on_ping {
        tokio::time::pause();
        for _ in 0..33 {
            tokio::time::advance(Duration::from_secs(1)).await;
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
        }
        tokio::time::resume();
    } else {
        stream
            .send_vp9(synthetic_vp9_keyframe(640, 360, &[1]))
            .unwrap();
    }
    let err = stream
        .receive_result(Some(Duration::from_secs(4)))
        .await
        .unwrap_err();
    stream.close().await.unwrap();
    server.stop();
    err
}

async fn check_rejected_reconnect(status: u16, stall_on_ping: bool) {
    let err = rejected_reconnect(status, stall_on_ping, None).await;
    assert!(
        matches!(err, crate::span03::SpanError::Api{status:Some(code),..} if code==status),
        "{err:?}"
    );
}

#[tokio::test]
async fn unrepresentable_reconnect_deadline_fails_without_panicking() {
    let err = rejected_reconnect(401, false, Some(u64::MAX)).await;
    assert!(
        matches!(err, crate::span03::SpanError::Protocol(ref reason) if reason.contains("hold_seconds")),
        "{err:?}"
    );
}

#[tokio::test]
async fn reconnect_preserves_permanent_http_errors() {
    for code in [401, 404] {
        check_rejected_reconnect(code, false).await;
    }
}
#[tokio::test]
async fn heartbeat_detects_half_open_websocket() {
    check_rejected_reconnect(401, true).await;
}
