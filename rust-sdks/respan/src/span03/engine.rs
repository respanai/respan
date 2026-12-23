//! Client-side Filter, Event, Current Values, and Timeline engine.
//!
//! Implements the exact shared Span conformance specification (`spec/signals/*.json`)
//! across all 8 canonical filter parameters (`debounce`, `hysteresis`, `throttle`, `timeout`,
//! `window`, `deadband`, `integer`, `min_conf`) and all Span-03 question kinds.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::span03::error::{SpanError, Result};
use crate::span03::protocol::{Answer, FrameResult, Kind, Point, Question, Rect, Value};

const EPSILON: f64 = 1e-6;

/// Per-question client-side filter configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilterOptions {
    #[serde(default)]
    pub debounce: Option<DebounceSpec>,
    #[serde(default)]
    pub hysteresis: Option<(f64, f64)>,
    #[serde(default)]
    pub throttle: Option<f64>,
    #[serde(default)]
    pub timeout: Option<f64>,
    #[serde(default)]
    pub window: Option<f64>,
    #[serde(default)]
    pub deadband: Option<f64>,
    #[serde(default)]
    pub integer: Option<bool>,
    #[serde(default, alias = "minConf")]
    pub min_conf: Option<f64>,
}

impl FilterOptions {
    fn validate(&self, kind: &Kind) -> Result<()> {
        let state = self.debounce.is_some() || self.hysteresis.is_some() || self.timeout.is_some();
        let count = self.window.is_some() || self.deadband.is_some() || self.integer.is_some();
        if (state && !matches!(kind, Kind::YesNo | Kind::Choice(_)))
            || (count && !matches!(kind, Kind::Count))
            || (self.throttle.is_some() && !matches!(kind, Kind::Moment))
        {
            return Err(SpanError::InvalidConfig(
                "incompatible filter for question type".into(),
            ));
        }
        if [
            self.throttle,
            self.timeout,
            self.window,
            self.deadband,
            self.min_conf,
        ]
        .into_iter()
        .flatten()
        .any(|v| !v.is_finite() || v < 0.0)
            || self.min_conf.is_some_and(|c| c > 1.0)
        {
            return Err(SpanError::InvalidConfig(
                "invalid filter bounds".into(),
            ));
        }
        Ok(())
    }
}

/// Scalar or asymmetric `(on, off)` debounce duration in video seconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DebounceSpec {
    Scalar(f64),
    Pair(f64, f64),
}

impl DebounceSpec {
    pub fn as_pair(self) -> (f64, f64) {
        match self {
            Self::Scalar(v) => (v, v),
            Self::Pair(on, off) => (on, off),
        }
    }
}

/// Spatial location attached to a moment event.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WhereLoc {
    #[serde(default)]
    pub point: Option<[f64; 2]>,
    #[serde(default, rename = "box", alias = "box_coords")]
    pub box_coords: Option<[f64; 4]>,
}

/// Typed semantic event emitted by [`FilterEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    StateStarted {
        id: String,
        name: String,
        #[serde(default)]
        source: String,
        t: f64,
        confirmed_t: f64,
        value: serde_json::Value,
        previous: serde_json::Value,
        conf: f64,
    },
    StateEnded {
        id: String,
        name: String,
        #[serde(default)]
        source: String,
        t: f64,
        start_t: f64,
        duration: f64,
        value: serde_json::Value,
        peak_conf: f64,
        reason: String,
    },
    EventFired {
        name: String,
        #[serde(default)]
        source: String,
        t: f64,
        conf: f64,
        #[serde(
            default,
            rename = "where",
            alias = "where_loc",
            skip_serializing_if = "Option::is_none"
        )]
        where_loc: Option<WhereLoc>,
    },
    CountChanged {
        name: String,
        #[serde(default)]
        source: String,
        t: f64,
        value: f64,
        previous: Option<f64>,
    },
}

/// Round half to even (Python `round()` semantics pinned by `spec/signals/`).
pub fn round_half_to_even(x: f64) -> f64 {
    x.round_ties_even() + 0.0
}

#[derive(Debug, Clone, PartialEq)]
enum StateValue {
    YesNo(bool),
    Choice(String),
}

impl From<StateValue> for serde_json::Value {
    fn from(value: StateValue) -> Self {
        match value {
            StateValue::YesNo(b) => Self::Bool(b),
            StateValue::Choice(s) => Self::String(s),
        }
    }
}

#[derive(Debug, Clone)]
pub struct StateMachine {
    name: String,
    is_yes_no: bool,
    debounce_on: f64,
    debounce_off: f64,
    hysteresis: Option<(f64, f64)>,
    timeout: f64,
    min_conf: Option<f64>,
    current: Option<StateValue>,
    state_id: Option<String>,
    start_t: f64,
    peak_conf: f64,
    candidate: Option<StateValue>,
    candidate_since: f64,
    candidate_conf: f64,
    last_t: Option<f64>,
    last_source: String,
    count: u64,
}

impl StateMachine {
    pub fn new(name: String, is_yes_no: bool, opts: &FilterOptions) -> Result<Self> {
        let (debounce_on, debounce_off) = opts
            .debounce
            .map(DebounceSpec::as_pair)
            .unwrap_or((0.6, 1.0));
        if !debounce_on.is_finite()
            || !debounce_off.is_finite()
            || debounce_on < 0.0
            || debounce_off < 0.0
        {
            return Err(SpanError::InvalidConfig(
                "debounce times must be >= 0".to_string(),
            ));
        }
        if let Some((upper, lower)) = opts.hysteresis {
            if !is_yes_no {
                return Err(SpanError::InvalidConfig(
                    "hysteresis applies to yes_no watches only".to_string(),
                ));
            }
            if !(0.0 <= lower && lower <= upper && upper <= 1.0) {
                return Err(SpanError::InvalidConfig(
                    "hysteresis needs (upper, lower) with 0 <= lower <= upper <= 1".to_string(),
                ));
            }
        }
        Ok(Self {
            name,
            is_yes_no,
            debounce_on,
            debounce_off,
            hysteresis: opts.hysteresis,
            timeout: opts.timeout.unwrap_or(3.0),
            min_conf: opts.min_conf,
            current: None,
            state_id: None,
            start_t: 0.0,
            peak_conf: 0.0,
            candidate: None,
            candidate_since: 0.0,
            candidate_conf: 0.0,
            last_t: None,
            last_source: String::new(),
            count: 0,
        })
    }

    fn tracked(&self, val: &Option<StateValue>) -> bool {
        match val {
            None => false,
            Some(v) => {
                if self.is_yes_no {
                    *v == StateValue::YesNo(true)
                } else {
                    true
                }
            }
        }
    }

    pub fn active(&self) -> bool {
        self.tracked(&self.current)
    }

    #[cfg(test)]
    pub fn since(&self) -> Option<f64> {
        if self.active() {
            Some(self.start_t)
        } else {
            None
        }
    }

    pub fn current_value(&self) -> serde_json::Value {
        self.current.clone().map(Into::into).unwrap_or_default()
    }

    fn delay_for(&self, val: &Option<StateValue>) -> f64 {
        if self.tracked(val) {
            self.debounce_on
        } else if self.active() {
            self.debounce_off
        } else {
            0.0
        }
    }

    fn classify(
        &self,
        input: StateValue,
        conf: f64,
        probability: Option<f64>,
    ) -> Option<StateValue> {
        if self.min_conf.is_some_and(|min| conf < min) {
            return None;
        }
        let (StateValue::YesNo(raw), Some((upper, lower))) = (&input, self.hysteresis) else {
            return Some(input);
        };
        let p = probability.unwrap_or(if *raw { conf } else { 1.0 - conf });
        Some(StateValue::YesNo(
            if self.current == Some(StateValue::YesNo(true)) {
                p > lower
            } else {
                p >= upper
            },
        ))
    }

    fn end_state(&mut self, t: f64, reason: &str, source: &str) -> Vec<StreamEvent> {
        if !self.active() {
            return Vec::new();
        }
        let Some(id) = self.state_id.take() else {
            return Vec::new();
        };
        let value = self.current.clone().map(Into::into).unwrap_or_default();
        vec![StreamEvent::StateEnded {
            id,
            name: self.name.clone(),
            source: source.to_string(),
            t,
            start_t: self.start_t,
            duration: (t - self.start_t).max(0.0),
            value,
            peak_conf: self.peak_conf,
            reason: reason.to_string(),
        }]
    }

    fn update(
        &mut self,
        t: f64,
        source: &str,
        input: Option<StateValue>,
        conf: f64,
        probability: Option<f64>,
    ) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if let Some(last_t) = self.last_t {
            if t - last_t > self.timeout {
                events.extend(self.end_state(last_t, "stale", source));
                self.current = None;
                self.candidate = None;
            }
        }
        self.last_t = Some(t);
        self.last_source.clear();
        self.last_source.push_str(source);

        let value = input.and_then(|v| self.classify(v, conf, probability));
        if value.is_none() {
            return events;
        }

        if value == self.current {
            self.candidate = None;
            if self.active() && conf > self.peak_conf {
                self.peak_conf = conf;
            }
            return events;
        }
        if value != self.candidate {
            self.candidate = value.clone();
            self.candidate_since = t;
            self.candidate_conf = conf;
        } else if conf > self.candidate_conf {
            self.candidate_conf = conf;
        }
        if t - self.candidate_since < self.delay_for(&value) - EPSILON {
            return events;
        }

        let begin = self.candidate_since;
        events.extend(self.end_state(begin, "changed", source));
        let previous = self.current.clone().map(Into::into).unwrap_or_default();
        self.current = value.clone();
        self.candidate = None;

        if self.tracked(&value) {
            self.count += 1;
            let id = format!("{}-{}", self.name, self.count);
            self.state_id = Some(id.clone());
            self.start_t = begin;
            self.peak_conf = self.candidate_conf;
            events.push(StreamEvent::StateStarted {
                id,
                name: self.name.clone(),
                source: source.to_owned(),
                t: begin,
                confirmed_t: t,
                value: value.map(Into::into).unwrap_or_default(),
                previous,
                conf: self.candidate_conf,
            });
        }
        events
    }

    pub fn finish(&mut self, reason: &str) -> Vec<StreamEvent> {
        let end_t = self.last_t.unwrap_or(self.start_t);
        let source = self.last_source.clone();
        let events = self.end_state(end_t, reason, &source);
        self.current = None;
        self.candidate = None;
        self.last_t = None;
        events
    }
}

#[derive(Debug, Clone)]
pub struct EventMachine {
    name: String,
    throttle: f64,
    min_conf: Option<f64>,
    pub last_fired: Option<f64>,
    pub count: u64,
    last_delivered: Option<f64>,
}

impl EventMachine {
    pub fn new(name: String, opts: &FilterOptions) -> Result<Self> {
        let throttle = opts.throttle.unwrap_or(0.0);
        if throttle < 0.0 {
            return Err(SpanError::InvalidConfig(
                "throttle must be >= 0".to_string(),
            ));
        }
        Ok(Self {
            name,
            throttle,
            min_conf: opts.min_conf,
            last_fired: None,
            count: 0,
            last_delivered: None,
        })
    }

    fn update_moment(
        &mut self,
        onset: f64,
        source: &str,
        fired: bool,
        conf: f64,
        location: Option<&WhereLoc>,
    ) -> Vec<StreamEvent> {
        if !fired {
            return Vec::new();
        }

        if let Some(min_c) = self.min_conf {
            if conf < min_c {
                return Vec::new();
            }
        }

        self.last_fired = Some(onset);
        self.count += 1;
        if !self.admit(onset) {
            return Vec::new();
        }
        vec![StreamEvent::EventFired {
            name: self.name.clone(),
            source: source.to_owned(),
            t: onset,
            conf,
            where_loc: location.cloned(),
        }]
    }

    fn admit(&mut self, t: f64) -> bool {
        if self.throttle <= 0.0 {
            return true;
        }
        if let Some(last) = self.last_delivered {
            if t - last < self.throttle {
                return false;
            }
        }
        self.last_delivered = Some(t);
        true
    }
}

#[derive(Debug, Clone)]
pub struct CountMachine {
    name: String,
    window: f64,
    deadband: f64,
    integer: bool,
    min_conf: Option<f64>,
    samples: VecDeque<(f64, f64)>,
    pub level: Option<f64>,
}

impl CountMachine {
    pub fn new(name: String, opts: &FilterOptions) -> Result<Self> {
        let window = opts.window.unwrap_or(1.0);
        let deadband = opts.deadband.unwrap_or(0.6);
        if window < 0.0 || deadband < 0.0 {
            return Err(SpanError::InvalidConfig(
                "window and deadband must be >= 0".to_string(),
            ));
        }
        Ok(Self {
            name,
            window,
            deadband,
            integer: opts.integer.unwrap_or(true),
            min_conf: opts.min_conf,
            samples: VecDeque::new(),
            level: None,
        })
    }

    fn update_count(&mut self, t: f64, source: &str, val: f64, conf: f64) -> Vec<StreamEvent> {
        if !val.is_finite() {
            return Vec::new();
        }
        if let Some(min_c) = self.min_conf {
            if conf < min_c {
                return Vec::new();
            }
        }
        self.samples.push_back((t, val));
        while let Some(&(st, _)) = self.samples.front() {
            if t - st > self.window {
                self.samples.pop_front();
            } else {
                break;
            }
        }
        let mut vals: Vec<f64> = self.samples.iter().map(|&(_, v)| v).collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mid = vals.len() / 2;
        let smoothed = if vals.len() % 2 == 1 {
            vals[mid]
        } else {
            let (a, b) = (vals[mid - 1], vals[mid]);
            let sum = a + b;
            if sum.is_finite() {
                sum / 2.0
            } else {
                a / 2.0 + b / 2.0
            }
        };

        if let Some(prev) = self.level {
            if (smoothed - prev).abs() < self.deadband {
                return Vec::new();
            }
        }
        let level = if self.integer {
            round_half_to_even(smoothed)
        } else {
            smoothed
        };
        if self.level == Some(level) {
            return Vec::new();
        }
        let previous = self.level;
        self.level = Some(level);
        vec![StreamEvent::CountChanged {
            name: self.name.clone(),
            source: source.to_owned(),
            t,
            value: level,
            previous,
        }]
    }
}

#[derive(Debug, Clone)]
pub struct LocationMachine {
    is_points: bool,
    min_conf: Option<f64>,
    points: Vec<Point>,
    boxes: Vec<Rect>,
}

impl LocationMachine {
    pub fn new(is_points: bool, opts: &FilterOptions) -> Self {
        Self {
            is_points,
            min_conf: opts.min_conf,
            points: Vec::new(),
            boxes: Vec::new(),
        }
    }

    fn update_v2(&mut self, value: &Value, conf: f64) {
        if let Some(min_c) = self.min_conf {
            if conf < min_c {
                return;
            }
        }
        match value {
            Value::Points(pts) => self.points.clone_from(pts),
            Value::Boxes(bxs) => self.boxes.clone_from(bxs),
            _ => {}
        }
    }

    fn current_value(&self) -> serde_json::Value {
        if self.is_points {
            serde_json::to_value(&self.points).unwrap_or(serde_json::Value::Null)
        } else {
            serde_json::to_value(&self.boxes).unwrap_or(serde_json::Value::Null)
        }
    }
}

#[derive(Debug, Clone)]
enum Machine {
    State(StateMachine),
    Event(EventMachine),
    Count(CountMachine),
    Location(LocationMachine),
}

const MAX_TIMELINE_EVENTS: usize = 10_000;

/// Complete client-side perception state engine (Filters + Events + Values + Timeline).
#[derive(Debug, Clone)]
pub struct FilterEngine {
    order: Vec<String>,
    machines: BTreeMap<String, Machine>,
    events: Vec<StreamEvent>,
}

impl FilterEngine {
    fn record_events(&mut self, emitted: &[StreamEvent]) {
        self.events.extend(emitted.iter().cloned());
        if self.events.len() > MAX_TIMELINE_EVENTS {
            let excess = self.events.len() - MAX_TIMELINE_EVENTS;
            self.events.drain(0..excess);
        }
    }
    pub fn new(questions: &[Question], filters: &BTreeMap<String, FilterOptions>) -> Result<Self> {
        let known = crate::span03::protocol::validate_questions(questions)?;
        for key in filters.keys() {
            if !known.contains(key.as_str()) {
                return Err(SpanError::InvalidConfig(format!(
                    "filter references unknown question id '{key}'"
                )));
            }
        }

        let mut order = Vec::with_capacity(questions.len());
        let mut machines = BTreeMap::new();
        for q in questions {
            let opts = filters.get(&q.id).cloned().unwrap_or_default();
            opts.validate(&q.kind)?;
            let m = match q.kind {
                Kind::YesNo => Machine::State(StateMachine::new(q.id.clone(), true, &opts)?),
                Kind::Choice(_) => Machine::State(StateMachine::new(q.id.clone(), false, &opts)?),
                Kind::Moment => Machine::Event(EventMachine::new(q.id.clone(), &opts)?),
                Kind::Count => Machine::Count(CountMachine::new(q.id.clone(), &opts)?),
                Kind::Points { .. } => Machine::Location(LocationMachine::new(true, &opts)),
                Kind::Boxes { .. } => Machine::Location(LocationMachine::new(false, &opts)),
            };
            order.push(q.id.clone());
            machines.insert(q.id.clone(), m);
        }

        Ok(Self {
            order,
            machines,
            events: Vec::new(),
        })
    }

    /// Process one [`FrameResult`] and return any newly emitted semantic events.
    pub fn process_frame(&mut self, frame: &FrameResult) -> Vec<StreamEvent> {
        if self.machines.is_empty() {
            return Vec::new();
        }
        let mut emitted = Vec::new();
        for ans in &frame.answers {
            emitted.extend(self.process_answer(frame.t, ans));
        }
        self.record_events(&emitted);
        emitted
    }

    /// Process a single [`Answer`] at video timestamp `t`.
    fn process_answer(&mut self, t: f64, ans: &Answer) -> Vec<StreamEvent> {
        let Some(machine) = self.machines.get_mut(&ans.question) else {
            return Vec::new();
        };
        let conf = ans.confidence;
        match (machine, &ans.value) {
            (Machine::State(sm), Value::YesNo(b)) if sm.is_yes_no => sm.update(
                t,
                crate::span03::protocol::DEFAULT_MODEL,
                Some(StateValue::YesNo(*b)),
                conf,
                None,
            ),
            (Machine::State(sm), Value::Choice(s)) if !sm.is_yes_no => sm.update(
                t,
                crate::span03::protocol::DEFAULT_MODEL,
                Some(StateValue::Choice(s.clone())),
                conf,
                None,
            ),
            (Machine::Event(em), Value::Moment(fired)) => {
                em.update_moment(t, crate::span03::protocol::DEFAULT_MODEL, *fired, conf, None)
            }
            (Machine::Count(cm), Value::Count(v)) => {
                cm.update_count(t, crate::span03::protocol::DEFAULT_MODEL, *v, conf)
            }
            (Machine::Location(lm), val) => {
                lm.update_v2(val, conf);
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// Close all active states when a stream finishes.
    pub fn finish(&mut self, reason: &str) -> Vec<StreamEvent> {
        let mut emitted = Vec::new();
        for name in &self.order {
            if let Some(Machine::State(sm)) = self.machines.get_mut(name) {
                emitted.extend(sm.finish(reason));
            }
        }
        self.record_events(&emitted);
        emitted
    }

    /// Current filtered value per question (`stream.values`).
    pub fn values(&self) -> BTreeMap<String, serde_json::Value> {
        let mut out = BTreeMap::new();
        for name in &self.order {
            if let Some(m) = self.machines.get(name) {
                let val = match m {
                    Machine::State(sm) => sm.current_value(),
                    Machine::Event(em) => em
                        .last_fired
                        .map(serde_json::Value::from)
                        .unwrap_or(serde_json::Value::Null),
                    Machine::Count(cm) => cm
                        .level
                        .map(serde_json::Value::from)
                        .unwrap_or(serde_json::Value::Null),
                    Machine::Location(lm) => lm.current_value(),
                };
                out.insert(name.clone(), val);
            }
        }
        out
    }

    /// All emitted events recorded in timeline order.
    pub fn events(&self) -> &[StreamEvent] {
        &self.events
    }

    /// Render a clean human- and LLM-readable timeline summary (`stream.timeline.to_text()`).
    pub fn timeline_text(&self) -> String {
        let mut lines = Vec::with_capacity(self.events.len());
        for ev in &self.events {
            match ev {
                StreamEvent::StateStarted {
                    name,
                    t,
                    value,
                    conf,
                    ..
                } => {
                    lines.push(format!("{t:6.1}s  START  {name}={value} (conf={conf:.2})"));
                }
                StreamEvent::StateEnded {
                    name,
                    t,
                    duration,
                    reason,
                    ..
                } => {
                    lines.push(format!(
                        "{t:6.1}s  END    {name} ({duration:.1}s, {reason})"
                    ));
                }
                StreamEvent::EventFired { name, t, conf, .. } => {
                    lines.push(format!("{t:6.1}s  FIRED  {name} (conf={conf:.2})"));
                }
                StreamEvent::CountChanged {
                    name,
                    t,
                    value,
                    previous,
                    ..
                } => {
                    let prev = previous
                        .map(|p| format!("{p}"))
                        .unwrap_or_else(|| "none".to_string());
                    lines.push(format!("{t:6.1}s  COUNT  {name}: {prev} -> {value}"));
                }
            }
        }
        lines.join("\n")
    }
}

#[cfg(test)]
#[path = "../../tests/internal/signals.rs"]
pub(crate) mod fixtures;
