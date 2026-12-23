//! Runs ALL 50 shared conformance cases in `spec/signals/*.json` through the v2 [`FilterEngine`].

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use crate::span03::engine::{
    fixtures::SpecObservation, FilterEngine, FilterOptions, StreamEvent, WhereLoc,
};
use crate::span03::{Answer, FrameResult, Kind, Question, Value as AnswerValue};
use serde_json::{json, Value};

const TOLERANCE: f64 = 1e-6;

fn parse_where(val: Option<&Value>) -> Option<WhereLoc> {
    let Value::Object(map) = val? else {
        return None;
    };
    let point = map.get("point").and_then(|p| p.as_array()).and_then(|a| {
        if a.len() == 2 {
            Some([a[0].as_f64()?, a[1].as_f64()?])
        } else {
            None
        }
    });
    let box_coords = map.get("box").and_then(|b| b.as_array()).and_then(|a| {
        if a.len() == 4 {
            Some([
                a[0].as_f64()?,
                a[1].as_f64()?,
                a[2].as_f64()?,
                a[3].as_f64()?,
            ])
        } else {
            None
        }
    });
    Some(WhereLoc { point, box_coords })
}

fn parse_obs(defaults: &serde_json::Map<String, Value>, raw: &Value) -> SpecObservation {
    let mut merged = defaults.clone();
    if let Some(obj) = raw.as_object() {
        for (k, v) in obj {
            merged.insert(k.clone(), v.clone());
        }
    }
    let mut probs = BTreeMap::new();
    if let Some(Value::Object(pm)) = merged.get("probs") {
        for (k, v) in pm {
            if let Some(f) = v.as_f64() {
                probs.insert(k.clone(), f);
            }
        }
    }
    SpecObservation {
        t: merged.get("t").and_then(Value::as_f64).unwrap_or(0.0),
        source: merged
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or("span-03-v14")
            .to_string(),
        value: merged.get("value").cloned(),
        conf: merged.get("conf").and_then(Value::as_f64),
        probs,
        fired: merged.get("fired").and_then(Value::as_bool),
        onset: merged.get("onset").and_then(Value::as_f64),
        where_loc: parse_where(merged.get("where")),
    }
}

fn event_to_spec_json(ev: &StreamEvent) -> Value {
    match ev {
        StreamEvent::StateStarted {
            id,
            name,
            source,
            t,
            confirmed_t,
            value,
            previous,
            conf,
        } => json!({
            "type": "state_started",
            "t": t,
            "name": name,
            "source": source,
            "id": id,
            "value": value,
            "previous": previous,
            "confirmed_t": confirmed_t,
            "conf": conf,
        }),
        StreamEvent::StateEnded {
            id,
            name,
            source,
            t,
            start_t,
            duration,
            value,
            peak_conf,
            reason,
        } => json!({
            "type": "state_ended",
            "t": t,
            "name": name,
            "source": source,
            "id": id,
            "value": value,
            "start_t": start_t,
            "peak_conf": peak_conf,
            "reason": reason,
            "duration": duration,
        }),
        StreamEvent::EventFired {
            name,
            source,
            t,
            conf,
            where_loc,
        } => {
            let where_val = match where_loc {
                Some(w) => json!({
                    "point": w.point,
                    "box": w.box_coords,
                }),
                None => Value::Null,
            };
            json!({
                "type": "event_fired",
                "t": t,
                "name": name,
                "source": source,
                "conf": conf,
                "where": where_val,
            })
        }
        StreamEvent::CountChanged {
            name,
            source,
            t,
            value,
            previous,
        } => json!({
            "type": "count_changed",
            "t": t,
            "name": name,
            "source": source,
            "value": value,
            "previous": previous,
        }),
    }
}

fn same_json(actual: &Value, expected: &Value) -> bool {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
            (Some(fa), Some(fb)) => (fa - fb).abs() <= TOLERANCE,
            _ => a == b,
        },
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| same_json(x, y))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && b.iter()
                    .all(|(k, v)| a.get(k).map(|av| same_json(av, v)).unwrap_or(false))
        }
        _ => actual == expected,
    }
}

/// Runs a single spec/signals case strictly through the SDK's `FilterOptions::from_json`
/// and `FilterEngine::for_signal` (question-to-watch mapping & option validation in SDK code).
fn run_case(case: &Value) -> Result<Value, String> {
    let signal_kind = case["signal"].as_str().ok_or("missing signal")?;
    let watch = &case["watch"];
    let watch_type = watch["type"].as_str().ok_or("missing watch.type")?;
    let watch_name = watch["name"].as_str().unwrap_or("w").to_string();
    let watch_text = watch["text"].as_str().unwrap_or("watch").to_string();
    let choice_options = watch.get("options").and_then(Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect()
    });

    let mut opts = FilterOptions::from_json(case.get("options")).map_err(|e| e.to_string())?;
    let gate = case.get("gate").and_then(Value::as_bool).unwrap_or(false);
    if signal_kind == "event" && !gate && opts.throttle.is_some_and(|v| v > 0.0) {
        opts.throttle = None;
    }
    let mut engine = FilterEngine::for_signal(
        signal_kind,
        watch_type,
        watch_name.clone(),
        watch_text,
        choice_options,
        opts,
    )
    .map_err(|e| e.to_string())?;

    let defaults = case
        .get("defaults")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let empty_vec = Vec::new();
    let observations = case
        .get("observations")
        .and_then(Value::as_array)
        .unwrap_or(&empty_vec);
    let finishes = case
        .get("finish")
        .and_then(Value::as_array)
        .unwrap_or(&empty_vec);

    let mut events = Vec::new();
    for raw in observations {
        let obs = parse_obs(&defaults, raw);
        events.extend(engine.process_observation(&watch_name, &obs));
    }
    for reason in finishes {
        events.extend(engine.finish(reason.as_str().unwrap_or("session_ended")));
    }

    let ev_json: Vec<Value> = events.iter().map(event_to_spec_json).collect();
    Ok(json!({
        "events": ev_json,
        "final": engine.watch_final_state(&watch_name),
    }))
}

#[test]
fn all_50_shared_signal_spec_conformance_cases_pass_through_filter_engine() {
    let Some(dir) = crate::span03::shared_spec_dir("signals") else {
        return;
    };
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read spec/signals dir")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no spec/signals/*.json files found");

    let mut total = 0usize;
    for path in paths {
        let stem = path.file_stem().unwrap().to_string_lossy().to_string();
        let text = fs::read_to_string(&path).expect("read spec file");
        let root: Value = serde_json::from_str(&text).expect("parse spec JSON");
        let cases = root["cases"].as_array().expect("cases array");
        for case in cases {
            total += 1;
            let desc = case["description"].as_str().unwrap_or("unnamed");
            if case.get("raises").and_then(Value::as_bool).unwrap_or(false) {
                let res = run_case(case);
                assert!(res.is_err(), "[{stem}: {desc}] expected error, got {res:?}");
                continue;
            }
            let actual =
                run_case(case).unwrap_or_else(|e| panic!("[{stem}: {desc}] unexpected error: {e}"));
            let expected = &case["expected"];
            assert!(
                same_json(&actual["events"], &expected["events"]),
                "[{stem}: {desc}] events mismatch:\n  actual:   {}\n  expected: {}",
                actual["events"],
                expected["events"]
            );
            if let Some(exp_final) = expected.get("final") {
                assert!(
                    same_json(&actual["final"], exp_final),
                    "[{stem}: {desc}] final mismatch:\n  actual:   {}\n  expected: {}",
                    actual["final"],
                    exp_final
                );
            }
        }
    }
    assert_eq!(total, 50, "expected all 50 shared spec cases to run");
}

#[test]
fn v2_filter_engine_answer_decoding_and_question_mapping() {
    let questions = vec![
        Question {
            id: "door".into(),
            text: "is the door open?".into(),
            kind: Kind::YesNo,
        },
        Question {
            id: "mode".into(),
            text: "door mode".into(),
            kind: Kind::Choice(vec!["locked".into(), "ajar".into()]),
        },
        Question {
            id: "people".into(),
            text: "how many people?".into(),
            kind: Kind::Count,
        },
        Question {
            id: "fall".into(),
            text: "did someone fall?".into(),
            kind: Kind::Moment,
        },
    ];
    let mut filters = BTreeMap::new();
    filters.insert(
        "door".into(),
        FilterOptions::from_json(Some(&json!({"debounce": [0.2, 0.2]}))).unwrap(),
    );
    filters.insert(
        "mode".into(),
        FilterOptions::from_json(Some(&json!({"debounce": 0.0}))).unwrap(),
    );
    filters.insert(
        "people".into(),
        FilterOptions::from_json(Some(&json!({"window": 0.0, "deadband": 0.0}))).unwrap(),
    );
    filters.insert(
        "fall".into(),
        FilterOptions::from_json(Some(&json!({"throttle": 1.0}))).unwrap(),
    );

    let mut engine = FilterEngine::new(&questions, &filters).unwrap();

    let raw_answers: Vec<Answer> = serde_json::from_value(json!([
        {"question": "door", "value": {"yes_no": true}, "confidence": 0.95},
        {"question": "mode", "value": {"choice": "ajar"}, "confidence": 0.9},
        {"question": "people", "value": {"count": 3}, "confidence": 0.9},
        {"question": "fall", "value": {"moment": true}, "confidence": 0.92}
    ]))
    .expect("decode v2 Answer JSON");

    let ev0 = engine.process_frame(&FrameResult {
        client_seq: None,
        seq: 0,
        t: 0.0,
        answers: raw_answers,
        error: None,
        latency_ms: 4.0,
    });
    assert_eq!(ev0.len(), 3); // mode started, people count_changed, fall fired

    let ev1 = engine.process_frame(&FrameResult {
        client_seq: None,
        seq: 1,
        t: 0.2,
        answers: vec![Answer {
            question: "door".into(),
            value: AnswerValue::YesNo(true),
            confidence: 0.96,
            heatmap: None,
        }],
        error: None,
        latency_ms: 4.0,
    });
    assert_eq!(ev1.len(), 1);
    assert!(matches!(ev1[0], StreamEvent::StateStarted { ref name, .. } if name == "door"));
    assert_eq!(engine.values()["door"], json!(true));
    assert_eq!(engine.values()["mode"], json!("ajar"));
    assert_eq!(engine.values()["people"], json!(3.0));
}

#[test]
fn round_half_to_even_matches_python() {
    for (x, want) in [
        (0.5, 0.0),
        (1.5, 2.0),
        (2.5, 2.0),
        (-2.5, -2.0),
        (-0.3, 0.0),
        // Close to a tie is not a tie.
        (1.4999999999999, 1.0),
        (2.5000000000001, 3.0),
    ] {
        let got = crate::span03::engine::round_half_to_even(x);
        assert_eq!(got, want, "{x}");
        assert_eq!(got.is_sign_negative(), want < 0.0, "{x}");
    }
}

#[test]
fn event_location_roundtrip() {
    let value = serde_json::json!({"type":"event_fired","t":1.0,"name":"car","source":"camera","conf":0.9,
        "where":{"point":[0.2,0.3],"box":[0.1,0.2,0.3,0.4]}});
    let event: crate::span03::StreamEvent = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(event).unwrap(), value);
}

#[test]
fn wire_confidence_boundary() {
    let q = Question {
        id: "fall".into(),
        text: "fall?".into(),
        kind: Kind::Moment,
    };
    let options = FilterOptions {
        min_conf: Some(0.9),
        ..Default::default()
    };
    let mut engine = FilterEngine::new(&[q], &BTreeMap::from([("fall".into(), options)])).unwrap();
    for (seq, (value, expected)) in [("0.9", 1), ("0.899999999", 0), ("0.900000001", 1)]
        .into_iter()
        .enumerate()
    {
        let answer: Answer = serde_json::from_str(&format!(
            r#"{{"question":"fall","value":{{"moment":true}},"confidence":{value}}}"#
        ))
        .unwrap();
        let frame = FrameResult {
            seq: seq as u64,
            client_seq: None,
            t: seq as f64,
            answers: vec![answer],
            error: None,
            latency_ms: 0.0,
        };
        assert_eq!(
            engine.process_frame(&frame).len(),
            expected,
            "confidence {value}"
        );
    }
}

#[test]
fn finite_count_median() {
    let q = Question {
        id: "n".into(),
        text: "people?".into(),
        kind: Kind::Count,
    };
    let mut engine = FilterEngine::new(&[q], &BTreeMap::new()).unwrap();
    for (i, v) in [1e308, 1.5e308].into_iter().enumerate() {
        let answer = Answer {
            question: "n".into(),
            value: AnswerValue::Count(v),
            confidence: 1.0,
            heatmap: None,
        };
        engine.process_frame(&FrameResult {
            seq: i as u64,
            client_seq: None,
            t: i as f64,
            answers: vec![answer],
            error: None,
            latency_ms: 0.0,
        });
    }
    assert_eq!(engine.values()["n"], json!(1.25e308));
}

#[test]
fn rejects_non_object_or_overflowing_locations() {
    for raw in [
        json!({"points":[[0,0,1]]}),
        json!({"boxes":[[0,0,1,1,1]]}),
        json!({"points":[{"x":1e300,"y":0,"score":1}]}),
        json!({"boxes":[{"x0":0,"y0":0,"x1":1,"y1":1e300,"score":1}]}),
    ] {
        assert!(
            serde_json::from_value::<AnswerValue>(raw.clone()).is_err(),
            "accepted {raw}"
        );
    }
    let valid = json!({"points":[{"x":0,"y":0,"score":0.9,"extra":42}]});
    assert!(serde_json::from_value::<AnswerValue>(valid).is_ok());
}

#[test]
fn offline_question_validation() {
    for (text, kind) in [
        (" ", Kind::YesNo),
        ("pick?", Kind::Choice(vec![])),
        ("pick?", Kind::Choice(vec!["a".into(), "a".into()])),
    ] {
        let q = Question {
            id: "q".into(),
            text: text.into(),
            kind,
        };
        assert!(matches!(
            FilterEngine::new(&[q], &BTreeMap::new()),
            Err(crate::span03::SpanError::InvalidConfig(_))
        ));
    }
}
