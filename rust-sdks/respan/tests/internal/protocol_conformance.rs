//! Shared Span-03 v2 protocol conformance tests (`spec/protocol/*.json`).
//!
//! Auto-discovers and verifies ALL `spec/protocol/*.json` files:
//! * `vp9.json` (header parsing, v2 framing, invalid wire payloads)
//! * `replay_buffer.json` (keyframe-first, mid-GOP ack snapping, replay, caps)
//! * `image_resend.json` (unanswered images kept, released by results, resent on reattach)
//! * `close_codes.json` (canonical WebSocket close code classification)
//! * `http_errors.json` (canonical HTTP status/body error mapping and retryability)
//! * `questions.json` (question serialization and validation vectors)
//! * `state_machine.json` (states, timeouts, queue limits, HTTP retry statuses)

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use crate::span03::fixtures;
use crate::span03::{
    error::error_from_http,
    image_resend::{ImageResend, MAX_RESEND_BYTES, MAX_RESEND_IMAGES},
    protocol::*,
    replay_buffer::ReplayBuffer,
    vp9::{decode_v2_frame, encode_v2_frame_at, parse_vp9_header},
};
use fixtures::{synthetic_vp9_delta, synthetic_vp9_keyframe};
use serde_json::Value;

fn decode_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "hex string must have even length: '{s}'");
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    let (pairs, _) = bytes.as_chunks::<2>();
    for pair in pairs {
        let hi = (pair[0] as char).to_digit(16).expect("valid hex digit");
        let lo = (pair[1] as char).to_digit(16).expect("valid hex digit");
        out.push(((hi << 4) | lo) as u8);
    }
    out
}

fn verify_vp9(spec: &Value) {
    let parse_cases = spec["parse_cases"].as_array().expect("parse_cases array");
    assert!(!parse_cases.is_empty());
    for case in parse_cases {
        let desc = case["description"].as_str().unwrap_or("unnamed");
        let raw = decode_hex(case["hex"].as_str().expect("hex string"));
        let expect_ok = case["ok"].as_bool().expect("ok bool");
        let res = parse_vp9_header(&raw);
        if !expect_ok {
            assert!(
                res.is_err(),
                "[vp9 parse: {desc}] expected error, got {res:?}"
            );
            continue;
        }
        let info = res.unwrap_or_else(|e| panic!("[vp9 parse: {desc}] unexpected error: {e}"));
        assert_eq!(
            u64::from(info.profile),
            case["profile"].as_u64().expect("profile"),
            "[vp9 parse: {desc}] profile mismatch"
        );
        assert_eq!(
            info.is_keyframe,
            case["is_keyframe"].as_bool().expect("is_keyframe"),
            "[vp9 parse: {desc}] is_keyframe mismatch"
        );
        assert_eq!(
            info.show_frame,
            case["show_frame"].as_bool().expect("show_frame"),
            "[vp9 parse: {desc}] show_frame mismatch"
        );
        assert_eq!(
            info.width.map(u64::from),
            case["width"].as_u64(),
            "[vp9 parse: {desc}] width mismatch"
        );
        assert_eq!(
            info.height.map(u64::from),
            case["height"].as_u64(),
            "[vp9 parse: {desc}] height mismatch"
        );
    }

    let framing_cases = spec["framing_cases"]
        .as_array()
        .expect("framing_cases array");
    assert!(!framing_cases.is_empty());
    for case in framing_cases {
        let desc = case["description"].as_str().unwrap_or("unnamed");
        let seq = case["seq"].as_u64().expect("seq");
        let vp9 = decode_hex(case["vp9_hex"].as_str().expect("vp9_hex"));
        let expected_wire = decode_hex(case["wire_hex"].as_str().expect("wire_hex"));

        let encoded = encode_v2_frame_at(seq, &vp9, case["t_ms"].as_u64().unwrap())
            .unwrap_or_else(|e| panic!("[vp9 framing: {desc}] encode failed: {e}"));
        assert_eq!(
            encoded, expected_wire,
            "[vp9 framing: {desc}] wire mismatch"
        );

        let crate::span03::V2Frame {
            seq: decoded_seq,
            t_ms,
            vp9: decoded_vp9,
        } = decode_v2_frame(&expected_wire)
            .unwrap_or_else(|e| panic!("[vp9 framing: {desc}] decode failed: {e}"));
        assert_eq!(t_ms, case["t_ms"].as_u64().unwrap());
        assert_eq!(
            decoded_seq, seq,
            "[vp9 framing: {desc}] decoded seq mismatch"
        );
        assert_eq!(
            decoded_vp9,
            vp9.as_slice(),
            "[vp9 framing: {desc}] decoded vp9 mismatch"
        );
    }

    let invalid_wire_cases = spec["invalid_wire_cases"]
        .as_array()
        .expect("invalid_wire_cases array");
    assert!(!invalid_wire_cases.is_empty());
    for case in invalid_wire_cases {
        let desc = case["description"].as_str().unwrap_or("unnamed");
        let wire = decode_hex(case["wire_hex"].as_str().expect("wire_hex"));
        let res = decode_v2_frame(&wire);
        assert!(
            res.is_err(),
            "[vp9 invalid_wire: {desc}] expected error, got {res:?}"
        );
    }
}

fn verify_replay_buffer(spec: &Value) {
    let cases = spec["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty());

    let kf = synthetic_vp9_keyframe(640, 480, &[0xaa, 0xbb]);
    let delta = synthetic_vp9_delta(&[0xde, 0xad]);

    for case in cases {
        let desc = case["description"].as_str().unwrap_or("unnamed");
        let max_bytes = case["max_bytes"].as_u64().expect("max_bytes") as usize;
        let max_frames = case["max_frames"].as_u64().expect("max_frames") as usize;
        let mut buf = ReplayBuffer::new(max_bytes, max_frames);

        for (step_idx, step) in case["steps"].as_array().expect("steps").iter().enumerate() {
            let op = step["op"].as_str().expect("op");
            match op {
                "push_keyframe" | "push_delta" => {
                    let frame = if op == "push_keyframe" {
                        kf.clone()
                    } else {
                        delta.clone()
                    };
                    let res = buf.push(frame);
                    if step
                        .get("expect_error")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    {
                        assert!(
                            res.is_err(),
                            "[replay: {desc} step {step_idx}] expected push error, got {res:?}"
                        );
                    } else {
                        let got_seq = res.unwrap_or_else(|e| {
                            panic!("[replay: {desc} step {step_idx}] unexpected push error: {e}")
                        });
                        let expect_seq = step["expect_seq"].as_u64().expect("expect_seq");
                        assert_eq!(
                            got_seq, expect_seq,
                            "[replay: {desc} step {step_idx}] seq mismatch"
                        );
                    }
                }
                "apply_server_ack" => {
                    let seq = step["seq"].as_u64().expect("seq");
                    buf.apply_server_ack(seq);
                    let expect_seqs: Vec<u64> = step["expect_seqs"]
                        .as_array()
                        .expect("expect_seqs")
                        .iter()
                        .map(|v| v.as_u64().expect("seq u64"))
                        .collect();
                    let actual_seqs: Vec<u64> =
                        buf.frames_from(0).into_iter().map(|f| f.seq).collect();
                    assert_eq!(
                        actual_seqs, expect_seqs,
                        "[replay: {desc} step {step_idx}] buffered seqs mismatch after ack {seq}"
                    );
                }
                "resume" => {
                    let seq = step["seq"].as_u64().expect("seq");
                    let result = buf.resume(seq);
                    if step["expect_error"] == true {
                        assert!(matches!(
                            result,
                            Err(crate::span03::error::SpanError::ReplayExhausted)
                        ));
                    } else {
                        let actual: Vec<_> = result.unwrap().iter().map(|f| f.seq).collect();
                        assert_eq!(serde_json::json!(actual), step["expect_seqs"], "{desc}");
                    }
                }
                "frames_from" => {
                    let seq = step["seq"].as_u64().expect("seq");
                    let expect_seqs: Vec<u64> = step["expect_seqs"]
                        .as_array()
                        .expect("expect_seqs")
                        .iter()
                        .map(|v| v.as_u64().expect("seq u64"))
                        .collect();
                    let actual_seqs: Vec<u64> =
                        buf.frames_from(seq).into_iter().map(|f| f.seq).collect();
                    assert_eq!(
                        actual_seqs, expect_seqs,
                        "[replay: {desc} step {step_idx}] frames_from({seq}) mismatch"
                    );
                }
                "record_result" => {
                    let seq = step["seq"].as_u64().expect("seq");
                    buf.record_result_received(seq);
                    let expect_ack = step["expect_client_ack"]
                        .as_u64()
                        .expect("expect_client_ack");
                    assert_eq!(
                        buf.client_ack(),
                        expect_ack,
                        "[replay: {desc} step {step_idx}] client_ack mismatch"
                    );
                }
                other => panic!("[replay: {desc} step {step_idx}] unknown op '{other}'"),
            }
        }
    }
}

fn verify_close_codes(spec: &Value) {
    let cases = spec["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty());

    for case in cases {
        let code = case["code"].as_u64().expect("code") as u16;
        let expected_action = case["action"].as_str().expect("action");
        let expected_retryable = case["retryable"].as_bool().expect("retryable");

        let action = classify_close_code(code);
        let error = crate::span03::ErrorCode::from_ws_close(code);
        if expected_action == "fatal_protocol" {
            assert_eq!(error.error_type(), "protocol_error");
        }
        assert_eq!(error.is_retryable(), expected_retryable);
        assert_eq!(
            action.as_str(),
            expected_action,
            "close code {code} action mismatch"
        );
        assert_eq!(
            action.is_retryable(),
            expected_retryable,
            "close code {code} retryable mismatch"
        );
    }
}

fn verify_http_errors(spec: &Value) {
    let cases = spec["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty(), "empty HTTP error spec");

    for case in cases {
        let status = case["status"].as_u64().expect("status") as u16;
        let body_code = case["body_code"].as_str().expect("body_code");
        let expected_type = case["error_type"].as_str().expect("error_type");
        let expected_retryable = case["retryable"].as_bool().expect("retryable");

        let body = serde_json::json!({
            "error": body_code,
            "message": format!("simulated {body_code}"),
        })
        .to_string();
        let err = error_from_http(status, &body);
        assert_eq!(
            err.error_type(),
            expected_type,
            "HTTP {status} ({body_code}) error_type mismatch"
        );
        assert_eq!(
            err.is_retryable(),
            expected_retryable,
            "HTTP {status} ({body_code}) retryable mismatch"
        );
    }
}

fn verify_questions(spec: &Value) {
    let valid_cases = spec["valid_cases"].as_array().expect("valid_cases array");
    assert!(!valid_cases.is_empty());
    for case in valid_cases {
        let desc = case["description"].as_str().unwrap_or("unnamed");
        let q: Question = serde_json::from_value(case["question"].clone())
            .unwrap_or_else(|e| panic!("[questions valid: {desc}] deserialize failed: {e}"));
        q.validate()
            .unwrap_or_else(|e| panic!("[questions valid: {desc}] validate failed: {e}"));
        let roundtrip = serde_json::to_value(&q).expect("serialize question");
        assert_eq!(
            roundtrip, case["question"],
            "[questions valid: {desc}] roundtrip JSON mismatch"
        );
    }

    let invalid_cases = spec["invalid_cases"]
        .as_array()
        .expect("invalid_cases array");
    assert!(!invalid_cases.is_empty());
    for case in invalid_cases {
        let desc = case["description"].as_str().unwrap_or("unnamed");
        let parsed = serde_json::from_value::<Question>(case["question"].clone());
        let ok = match parsed {
            Ok(q) => q.validate().is_ok(),
            Err(_) => false,
        };
        assert!(
            !ok,
            "[questions invalid: {desc}] expected rejection for {}",
            case["question"]
        );
    }
}

fn verify_state_machine(spec: &Value) {
    let states: Vec<&str> = spec["states"]
        .as_array()
        .expect("states array")
        .iter()
        .map(|v| v.as_str().expect("state str"))
        .collect();
    let expected_states = [
        StreamState::Connecting,
        StreamState::Open,
        StreamState::Reconnecting,
        StreamState::Closing,
        StreamState::Closed,
        StreamState::Failed,
    ];
    let actual_states: Vec<&str> = expected_states.iter().map(|s| s.as_str()).collect();
    assert_eq!(actual_states, states, "state_machine states mismatch");

    let timeouts = spec["timeouts_s"].as_object().expect("timeouts_s object");
    assert_eq!(
        HTTP_REQUEST_TIMEOUT_S,
        timeouts["http_request"].as_u64().expect("http_request")
    );
    assert_eq!(
        WS_CONNECT_TIMEOUT_S,
        timeouts["ws_connect"].as_u64().expect("ws_connect")
    );
    assert_eq!(
        END_DRAIN_TIMEOUT_S,
        timeouts["end_drain"].as_u64().expect("end_drain")
    );
    assert_eq!(
        ACK_INTERVAL_S,
        timeouts["ack_interval"].as_u64().expect("ack_interval")
    );
    assert_eq!(
        DEFAULT_HOLD_SECONDS,
        timeouts["default_hold_seconds"]
            .as_u64()
            .expect("default_hold_seconds")
    );

    let limits = spec["limits"].as_object().expect("limits object");
    assert_eq!(
        limits["ack_every_results"],
        crate::span03::protocol::ACK_EVERY_RESULTS
    );
    assert_eq!(
        MAX_RESULT_QUEUE as u64,
        limits["max_result_queue"]
            .as_u64()
            .expect("max_result_queue")
    );
    assert_eq!(
        MAX_EVENT_QUEUE as u64,
        limits["max_event_queue"].as_u64().expect("max_event_queue")
    );
    assert_eq!(
        MAX_OUTBOUND_QUEUE as u64,
        limits["max_outbound_queue"]
            .as_u64()
            .expect("max_outbound_queue")
    );

    let retry_statuses: Vec<u16> = spec["http_retry_statuses"]
        .as_array()
        .expect("http_retry_statuses array")
        .iter()
        .map(|v| v.as_u64().expect("status u64") as u16)
        .collect();
    assert_eq!(
        HTTP_RETRY_STATUSES,
        retry_statuses.as_slice(),
        "http_retry_statuses mismatch"
    );
}

fn verify_image_resend(spec: &Value) {
    let limits = &spec["limits"];
    let limit = |case: &Value, key: &str| {
        case.get(key)
            .unwrap_or(&limits[key])
            .as_u64()
            .expect("numeric limit") as usize
    };
    assert_eq!(
        (MAX_RESEND_IMAGES, MAX_RESEND_BYTES),
        (
            limit(&Value::Null, "max_images"),
            limit(&Value::Null, "max_bytes")
        )
    );
    for case in spec["cases"].as_array().expect("cases array") {
        let desc = case["description"].as_str().unwrap_or("?");
        let mut images = ImageResend::new(limit(case, "max_images"), limit(case, "max_bytes"));
        for step in case["steps"].as_array().expect("steps array") {
            match step["op"].as_str().expect("op") {
                // Each image's first byte is its index, so a resend names what it carries.
                "send" => {
                    let size = step["size"].as_u64().expect("size") as usize;
                    images.record_sent(vec![images.sent() as u8; size]);
                }
                "result" => assert_eq!(
                    images.answered(step["client_seq"].as_u64().expect("client_seq")),
                    step["expect_delivered"]
                        .as_bool()
                        .expect("expect_delivered"),
                    "{desc}"
                ),
                "reattach" => {
                    assert_eq!(
                        images.image_base(),
                        step["expect_image_base"].as_u64(),
                        "{desc}"
                    );
                    let resent: Vec<u64> = images
                        .unanswered()
                        .iter()
                        .map(|i| u64::from(i[0]))
                        .collect();
                    let expected: Vec<u64> = step["expect_resend"]
                        .as_array()
                        .expect("expect_resend")
                        .iter()
                        .map(|v| v.as_u64().expect("index"))
                        .collect();
                    assert_eq!(resent, expected, "{desc}");
                }
                other => panic!("{desc}: unknown op {other}"),
            }
        }
    }
}

#[test]
fn all_discovered_protocol_spec_files_conform() {
    let Some(dir) = crate::span03::shared_spec_dir("protocol") else {
        return;
    };
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();
    assert!(
        paths.len() >= 6,
        "expected at least 6 spec/protocol/*.json files, found {}",
        paths.len()
    );

    let mut verified = BTreeSet::new();
    for path in paths {
        let stem = path
            .file_stem()
            .expect("file stem")
            .to_string_lossy()
            .to_string();
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let spec: Value = serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
        match stem.as_str() {
            "vp9" => verify_vp9(&spec),
            "replay_buffer" => verify_replay_buffer(&spec),
            "image_resend" => verify_image_resend(&spec),
            "close_codes" => verify_close_codes(&spec),
            "http_errors" => verify_http_errors(&spec),
            "questions" => verify_questions(&spec),
            "state_machine" => verify_state_machine(&spec),
            other => panic!(
                "unhandled protocol spec file '{other}.json' — add a conformance verifier in protocol_conformance.rs"
            ),
        }
        verified.insert(stem);
    }

    for required in [
        "vp9",
        "replay_buffer",
        "close_codes",
        "http_errors",
        "questions",
        "state_machine",
    ] {
        assert!(
            verified.contains(required),
            "missing required spec file '{required}.json'"
        );
    }
}

#[test]
fn reserved_frame_does_not_create_replay_gap() {
    let mut buf = ReplayBuffer::new(1 << 20, 1);
    let key = synthetic_vp9_keyframe(640, 360, &[1]);
    buf.push(key.clone()).unwrap();
    buf.apply_server_ack(1);
    let queued = buf.reserve(key, 100).unwrap();
    assert!(buf.resume(1).unwrap().is_empty());
    buf.retain(queued);
    assert_eq!(buf.resume(1).unwrap()[0].t_ms, 100);
}

#[test]
fn p7_oversized_single_gop_eviction_never_leaves_delta_at_head() {
    let kf = synthetic_vp9_keyframe(640, 480, &[0xaa, 0xbb]);
    let delta = synthetic_vp9_delta(&[0xde, 0xad]);

    let mut buf = ReplayBuffer::new(1024 * 1024, 3);
    assert_eq!(buf.push(kf.clone()).unwrap(), 0);
    assert_eq!(buf.push(delta.clone()).unwrap(), 1);
    assert_eq!(buf.push(delta.clone()).unwrap(), 2);
    // Pushing a 4th frame in the same GOP exceeds max_frames=3 with no second keyframe.
    assert_eq!(buf.push(delta).unwrap(), 3);

    let replay = buf.frames_from(0);
    if let Some(first) = replay.first() {
        assert!(
            first.is_keyframe,
            "replay buffer head must NEVER be a delta frame after eviction (got seq={})",
            first.seq
        );
    }
    assert!(
        buf.is_empty(),
        "oversized single GOP should be evicted cleanly"
    );

    // Next keyframe becomes the new decodable head.
    assert_eq!(buf.push(kf).unwrap(), 4);
    let replay2 = buf.frames_from(0);
    assert_eq!(replay2.len(), 1);
    assert!(replay2[0].is_keyframe);
    assert_eq!(replay2[0].seq, 4);
}

#[test]
fn n1_caught_up_server_ack_mid_gop_still_buffers_subsequent_deltas() {
    let kf = synthetic_vp9_keyframe(640, 480, &[0xaa, 0xbb]);
    let delta = synthetic_vp9_delta(&[0xde, 0xad]);

    let mut buf = ReplayBuffer::new(1024 * 1024, 100);
    assert_eq!(buf.push(kf).unwrap(), 0);
    assert_eq!(buf.push(delta.clone()).unwrap(), 1);
    assert_eq!(buf.push(delta.clone()).unwrap(), 2);

    // Server catches up and acks all buffered frames mid-GOP.
    buf.apply_server_ack(3);
    assert!(buf.is_empty());

    // Subsequent delta frames in the same GOP must still be buffered (awaiting_keyframe is NOT set on ack).
    assert_eq!(buf.push(delta.clone()).unwrap(), 3);
    assert_eq!(buf.push(delta).unwrap(), 4);

    let seqs: Vec<u64> = buf.frames_from(3).into_iter().map(|f| f.seq).collect();
    assert_eq!(seqs, vec![3, 4]);
}

#[test]
fn n2_oversized_gop_clear_skips_deltas_until_next_keyframe() {
    let kf = synthetic_vp9_keyframe(640, 480, &[0xaa, 0xbb]);
    let delta = synthetic_vp9_delta(&[0xde, 0xad]);

    let mut buf = ReplayBuffer::new(1024 * 1024, 3);
    assert_eq!(buf.push(kf.clone()).unwrap(), 0);
    assert_eq!(buf.push(delta.clone()).unwrap(), 1);
    assert_eq!(buf.push(delta.clone()).unwrap(), 2);
    // 4th frame in same GOP overflows max_frames=3 -> oversized GOP cleared, awaiting_keyframe=true.
    assert_eq!(buf.push(delta.clone()).unwrap(), 3);
    assert!(buf.is_empty());

    // Subsequent deltas still advance seq monotonically, but are NOT buffered at index 0.
    assert_eq!(buf.push(delta.clone()).unwrap(), 4);
    assert_eq!(buf.push(delta.clone()).unwrap(), 5);
    assert!(
        buf.is_empty(),
        "deltas after oversized GOP eviction must not be appended at index 0"
    );
    assert!(buf.frames_from(0).is_empty());

    // Next keyframe clears awaiting_keyframe and resumes normal buffering.
    assert_eq!(buf.push(kf).unwrap(), 6);
    assert_eq!(buf.push(delta).unwrap(), 7);
    let replay: Vec<(u64, bool)> = buf
        .frames_from(0)
        .into_iter()
        .map(|f| (f.seq, f.is_keyframe))
        .collect();
    assert_eq!(replay, vec![(6, true), (7, false)]);
}

#[test]
fn n2_lone_oversized_keyframe_is_evicted_and_sets_awaiting_keyframe() {
    // ReplayBuffer clamps max_bytes to >= 64 KiB, so build a 70 KiB keyframe.
    let huge_payload = vec![0x55u8; 70 * 1024];
    let huge_kf = synthetic_vp9_keyframe(640, 480, &huge_payload);
    let normal_kf = synthetic_vp9_keyframe(640, 480, &[0x11, 0x22]);
    let delta = synthetic_vp9_delta(&[0x33, 0x44]);

    let mut buf = ReplayBuffer::new(64 * 1024, 100);
    assert_eq!(buf.push(huge_kf).unwrap(), 0);
    assert!(
        buf.is_empty(),
        "lone keyframe exceeding max_bytes must be evicted"
    );
    assert_eq!(buf.total_bytes(), 0);

    // Following delta is skipped while awaiting_keyframe is true.
    assert_eq!(buf.push(delta.clone()).unwrap(), 1);
    assert!(buf.is_empty());

    // Normal keyframe resumes buffering cleanly.
    assert_eq!(buf.push(normal_kf).unwrap(), 2);
    assert_eq!(buf.push(delta).unwrap(), 3);
    let seqs: Vec<u64> = buf.frames_from(0).into_iter().map(|f| f.seq).collect();
    assert_eq!(seqs, vec![2, 3]);
}

#[test]
fn n7_unknown_server_message_types_are_accepted_while_malformed_fail() {
    let stats = ServerMsg::parse(r#"{"type":"stats","fps":5.0,"gpu_util":0.72}"#).unwrap();
    assert_eq!(
        stats,
        ServerMsg::Unknown {
            msg_type: "stats".to_string()
        }
    );

    let status = ServerMsg::parse(r#"{"type":"status","state":"warming","extra":[1,2]}"#).unwrap();
    assert_eq!(
        status,
        ServerMsg::Unknown {
            msg_type: "status".to_string()
        }
    );

    // Optional fields may be omitted. A present client_seq must be an integer.
    assert!(ServerMsg::parse(r#"{"type":"ended"}"#).is_ok());
    assert!(ServerMsg::parse(r#"{"type":"result","seq":1,"client_seq":null}"#).is_err());
    assert!(ServerMsg::parse("{bad json").is_err());
    assert!(ServerMsg::parse("[]").is_err());
    assert!(ServerMsg::parse(r#"{"seq":1}"#).is_err());
    assert!(ServerMsg::parse(r#"{"type":123}"#).is_err());
    assert!(ServerMsg::parse(r#"{"type":""}"#).is_err());

    // Malformed known messages still fail.
    assert!(ServerMsg::parse(r#"{"type":"ack"}"#).is_err());
    assert!(ServerMsg::parse(r#"{"type":"ack","seq":"bad"}"#).is_err());
    assert!(ServerMsg::parse(r#"{"type":"result"}"#).is_err());
    assert!(ServerMsg::parse(
        r#"{"type":"result","seq":0,"answers":[{"question":"q","value":null}]}"#
    )
    .is_err());
    assert!(ServerMsg::parse(r#"{"type":"ended","reason":42}"#).is_err());
}

#[test]
fn rejects_positional_heatmap() {
    let mut msg = serde_json::json!({"type":"result","seq":0,"answers":[{
        "question":"door","value":{"yes_no":true},"confidence":0.9,"heatmap":[1,1,"AA=="]
    }]});
    assert!(ServerMsg::parse(&msg.to_string()).is_err());
    msg["answers"][0]["heatmap"] = serde_json::json!({"w":1,"h":1,"cells":"AA=="});
    assert!(ServerMsg::parse(&msg.to_string()).is_ok());
}

#[test]
fn rejects_positional_records_directly() {
    assert!(serde_json::from_str::<crate::span03::Answer>(r#"["door",{"yes_no":true},0.9,null]"#).is_err());
    assert!(serde_json::from_str::<crate::span03::Heatmap>(r#"[1,1,"AA=="]"#).is_err());
}

#[test]
fn response_structs_require_objects() {
    assert!(serde_json::from_str::<crate::span03::FrameResult>("[0,null,1.0,[],null,10.0]").is_err());
    assert!(serde_json::from_str::<crate::span03::StreamStatus>(r#"["s","open",0,0,0,0]"#).is_err());
    assert!(serde_json::from_str::<crate::span03::CreateStreamResponse>(
        r#"["s","ws://localhost","mock",30]"#
    )
    .is_err());
    let created = serde_json::from_str::<crate::span03::CreateStreamResponse>(
        r#"{"id":"s","ws_url":"ws://localhost","token":"mock","future":true}"#,
    )
    .unwrap();
    assert_eq!(
        created.hold_seconds,
        crate::span03::protocol::DEFAULT_HOLD_SECONDS as f64
    );
    let fractional = serde_json::from_str::<crate::span03::CreateStreamResponse>(
        r#"{"id":"s","ws_url":"ws://localhost","token":"mock","hold_seconds":1.9}"#,
    )
    .unwrap();
    assert_eq!(fractional.hold_seconds, 1.9);
    assert!(serde_json::from_str::<crate::span03::StreamStatus>(r#"{"id":"s"}"#).is_ok());
}

#[test]
fn rejects_duplicate_record_fields() {
    assert!(
        serde_json::from_str::<crate::span03::Heatmap>(r#"{"w":1,"w":2,"h":1,"cells":"AA=="}"#).is_err()
    );
    assert!(serde_json::from_str::<crate::span03::Answer>(
        r#"{"question":"q","question":"other","value":{"yes_no":true},"confidence":0.9}"#
    )
    .is_err());
    assert!(serde_json::from_str::<crate::span03::Point>(r#"{"x":0,"y":0,"x":1,"score":0.7}"#).is_err());
    assert!(serde_json::from_str::<crate::span03::CreateStreamResponse>(
        r#"{"id":"x","id":"s","ws_url":"ws://localhost","token":"mock"}"#
    )
    .is_err());
}

#[test]
fn request_structs_require_objects() {
    assert!(serde_json::from_str::<crate::span03::Question>(r#"["door","open?","yes_no"]"#).is_err());
    assert!(serde_json::from_str::<crate::span03::StreamConfig>(r#"["span-03",640,[],{},{}]"#).is_err());
}

#[test]
fn location_kinds_require_object_options() {
    for key in ["points", "boxes"] {
        let question = |flags: serde_json::Value| {
            let value = serde_json::json!({"id":"p","text":"Where?","type":{(key):flags}});
            serde_json::from_str::<crate::span03::Question>(&value.to_string())
        };
        assert!(question(serde_json::json!([true])).is_err());
        assert!(question(serde_json::json!([])).is_err());
        assert!(question(serde_json::json!({"heatmap":true})).is_ok());
        assert!(question(serde_json::json!({})).is_ok());
    }
}

#[test]
fn websocket_control_messages_match_wire_format() {
    assert_eq!(
        serde_json::to_value(ClientMsg::Ack { seq: 1 }).unwrap(),
        serde_json::json!({"type":"ack", "seq":1})
    );
    assert_eq!(
        serde_json::to_value(ClientMsg::End).unwrap(),
        serde_json::json!({"type":"end"})
    );
}

#[test]
fn websocket_rejects_invalid_tags_and_duplicate_or_invalid_fields() {
    for raw in [
        r#"{"type":"ack","seq":1,"seq":9}"#,
        r#"{"type":"future","type":"ack","seq":0}"#,
        r#"{"type":"result","seq":0,"answers":[{"question":"q","question":"x","value":{"yes_no":true},"confidence":0.9}]}"#,
        r#"{"type":"result","seq":0,"answers":[{"question":"q","value":{"points":[{"x":0,"x":1,"y":0,"score":1}]},"confidence":1}]}"#,
        r#"{"type":"dropped","count":0,"reason":"test"}"#,
        r#"{"type":"0","type":"stats"}"#,
        r#"{"type":0}"#,
        r#"{"type":1,"seq":0}"#,
        r#"{"type":2,"count":1,"reason":"test"}"#,
        r#"{"type":3,"seq":0}"#,
        r#"{"type":4}"#,
        r#"["ack",{"seq":0}]"#,
    ] {
        assert!(ServerMsg::parse(raw).is_err(), "accepted {raw}");
    }
    // Unknown message types can use unrelated fields with arbitrary shapes.
    assert!(matches!(
        ServerMsg::parse(r#"{"type":"stats","seq":[],"answers":"n/a"}"#),
        Ok(ServerMsg::Unknown { .. })
    ));
    assert!(matches!(
        ServerMsg::parse(r#"{"type":"error","message":null}"#),
        Ok(ServerMsg::Error {code,message}) if code=="protocol_error" && message=="server error"
    ));
}
