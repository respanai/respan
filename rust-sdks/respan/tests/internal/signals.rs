use super::*;
impl FilterOptions {
    /// Parse filter options from a JSON object (used by config loaders and `spec/signals/*.json`),
    /// validating shapes and types strictly.
    pub fn from_json(opts: Option<&serde_json::Value>) -> Result<Self> {
        let Some(val) = opts.filter(|v| !v.is_null()) else {
            return Ok(Self::default());
        };
        if !val.is_object() {
            return Err(SpanError::InvalidConfig(
                "filter options must be a JSON object".into(),
            ));
        }
        // Explicit null is only meaningful for hysteresis. Missing keys inherit defaults.
        for field in [
            "debounce", "throttle", "timeout", "window", "deadband", "integer", "min_conf",
            "minConf",
        ] {
            if val.get(field).is_some_and(serde_json::Value::is_null) {
                return Err(SpanError::InvalidConfig(format!(
                    "{field} cannot be null"
                )));
            }
        }
        Self::deserialize(val).map_err(|err| SpanError::InvalidConfig(err.to_string()))
    }
}

/// Normalized observation input matching `spec/signals/*.json`.
#[derive(Debug, Clone, Default)]
pub struct SpecObservation {
    pub t: f64,
    pub source: String,
    pub value: Option<serde_json::Value>,
    pub conf: Option<f64>,
    pub probs: BTreeMap<String, f64>,
    pub fired: Option<bool>,
    pub onset: Option<f64>,
    pub where_loc: Option<WhereLoc>,
}

impl StateMachine {
    pub fn update_obs(&mut self, obs: &SpecObservation) -> Vec<StreamEvent> {
        let value = if self.is_yes_no {
            let raw = match &obs.value {
                Some(serde_json::Value::Bool(b)) => *b,
                Some(serde_json::Value::Number(n)) => n.as_f64().unwrap_or_default() != 0.0,
                Some(serde_json::Value::String(s)) => !s.is_empty(),
                Some(serde_json::Value::Null) | None => false,
                _ => true,
            };
            Some(StateValue::YesNo(raw))
        } else {
            obs.value
                .as_ref()
                .and_then(|v| v.as_str())
                .map(|s| StateValue::Choice(s.to_owned()))
        };
        self.update(
            obs.t,
            &obs.source,
            value,
            obs.conf.unwrap_or_default(),
            obs.probs.get("yes").copied(),
        )
    }
}
impl EventMachine {
    pub fn update_obs(&mut self, obs: &SpecObservation) -> Vec<StreamEvent> {
        self.update_moment(
            obs.onset.unwrap_or(obs.t),
            &obs.source,
            obs.fired.unwrap_or(false),
            obs.conf.unwrap_or_default(),
            obs.where_loc.as_ref(),
        )
    }
}
impl CountMachine {
    pub fn update_obs(&mut self, obs: &SpecObservation) -> Vec<StreamEvent> {
        let conf = obs.conf.unwrap_or(0.0);
        let val = match obs.value {
            Some(serde_json::Value::Number(ref n)) => match n.as_f64() {
                Some(v) => v,
                None => return Vec::new(),
            },
            Some(serde_json::Value::Bool(b)) => {
                if b {
                    1.0
                } else {
                    0.0
                }
            }
            Some(serde_json::Value::String(ref s)) => match s.parse::<f64>() {
                Ok(v) => v,
                Err(_) => return Vec::new(),
            },
            _ => return Vec::new(),
        };

        self.update_count(obs.t, &obs.source, val, conf)
    }
}
impl SpecObservation {
    fn location_value(&self, points: bool) -> Value {
        if points {
            let point = self.where_loc.as_ref().and_then(|w| w.point);
            Value::Points(
                point
                    .into_iter()
                    .map(|[x, y]| Point {
                        x: x as f32,
                        y: y as f32,
                        score: 1.0,
                    })
                    .collect(),
            )
        } else {
            let rect = self.where_loc.as_ref().and_then(|w| w.box_coords);
            Value::Boxes(
                rect.into_iter()
                    .map(|[x0, y0, x1, y1]| Rect {
                        x0: x0 as f32,
                        y0: y0 as f32,
                        x1: x1 as f32,
                        y1: y1 as f32,
                        score: 1.0,
                    })
                    .collect(),
            )
        }
    }
}

impl FilterEngine {
    /// Build a [`Question`] from a watch descriptor (`type`, `name`, `text`, optional `options`)
    /// and construct a single-watch [`FilterEngine`] while validating that `signal` (`"state"`,
    /// `"event"`, `"count"`, `"location"`) matches the watch kind.
    pub fn for_signal(
        signal: &str,
        watch_type: &str,
        name: impl Into<String>,
        text: impl Into<String>,
        choice_options: Option<Vec<String>>,
        opts: FilterOptions,
    ) -> Result<Self> {
        let kind = match watch_type {
            "yes_no" => Kind::YesNo,
            "choice" => Kind::Choice(
                choice_options.unwrap_or_else(|| vec!["a".to_string(), "b".to_string()]),
            ),
            "moment" => Kind::Moment,
            "number" | "count" => Kind::Count,
            "point" | "points" => Kind::Points { heatmap: false },
            "box" | "boxes" => Kind::Boxes { heatmap: false },
            other => {
                return Err(SpanError::InvalidConfig(format!(
                    "unknown watch type '{other}'"
                )));
            }
        };
        let compatible = match signal {
            "state" => matches!(kind, Kind::YesNo | Kind::Choice(_)),
            "event" => matches!(kind, Kind::Moment),
            "count" => matches!(kind, Kind::Count),
            "location" => matches!(kind, Kind::Points { .. } | Kind::Boxes { .. }),
            other => {
                return Err(SpanError::InvalidConfig(format!(
                    "unknown signal kind '{other}'"
                )));
            }
        };
        if !compatible {
            return Err(SpanError::InvalidConfig(format!(
                "signal '{signal}' is incompatible with watch type '{watch_type}'"
            )));
        }
        let id = name.into();
        let q = Question {
            id: id.clone(),
            text: text.into(),
            kind,
        };
        let mut filters = BTreeMap::new();
        filters.insert(id, opts);
        Self::new(&[q], &filters)
    }

    /// Process a normalized [`SpecObservation`] through the [`FilterEngine`] for `question_id`.
    pub fn process_observation(
        &mut self,
        question_id: &str,
        obs: &SpecObservation,
    ) -> Vec<StreamEvent> {
        let Some(machine) = self.machines.get_mut(question_id) else {
            return Vec::new();
        };
        let emitted = match machine {
            Machine::State(sm) => sm.update_obs(obs),
            Machine::Event(em) => em.update_obs(obs),
            Machine::Count(cm) => cm.update_obs(obs),
            Machine::Location(lm) => {
                lm.update_v2(&obs.location_value(lm.is_points), obs.conf.unwrap_or(0.0));
                Vec::new()
            }
        };
        self.record_events(&emitted);
        emitted
    }

    /// Inspect final watch state matching `spec/signals/*.json`'s `expected.final` schema.
    pub fn watch_final_state(&self, question_id: &str) -> serde_json::Value {
        match self.machines.get(question_id) {
            Some(Machine::State(sm)) => serde_json::json!({
                "value": sm.current_value(),
                "active": sm.active(),
                "since": sm.since(),
            }),
            Some(Machine::Event(em)) => serde_json::json!({
                "count": em.count,
                "last_fired": em.last_fired,
            }),
            Some(Machine::Count(cm)) => serde_json::json!({
                "value": cm.level,
            }),
            Some(Machine::Location(lm)) => {
                let bounds = lm
                    .boxes
                    .first()
                    .map(|b| [b.x0, b.y0, b.x1, b.y1].map(f64::from));
                let point = lm
                    .points
                    .first()
                    .map(|p| [p.x, p.y].map(f64::from))
                    .or_else(|| bounds.map(|[x0, y0, x1, y1]| [(x0 + x1) / 2.0, (y0 + y1) / 2.0]));
                serde_json::json!({"box": bounds, "point": point})
            }
            None => serde_json::Value::Null,
        }
    }
}
