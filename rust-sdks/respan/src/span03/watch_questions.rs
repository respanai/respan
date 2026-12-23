//! Shorthand inputs for watch. Wire configs keep their explicit IDs.
use crate::span03::{Kind, Question, StreamConfig};
use std::collections::HashSet;

impl Question {
    fn anonymous(text: impl Into<String>, kind: Kind) -> Self {
        Self {
            id: String::new(),
            text: text.into(),
            kind,
        }
    }

    /// Ask for a boolean answer. Watch assigns an ID unless you use `with_id`.
    pub fn yes_no(text: impl Into<String>) -> Self {
        Self::anonymous(text, Kind::YesNo)
    }

    /// Ask how many objects are visible.
    pub fn count(text: impl Into<String>) -> Self {
        Self::anonymous(text, Kind::Count)
    }

    /// Ask for one of the supplied options.
    pub fn choice(
        text: impl Into<String>,
        options: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self::anonymous(
            text,
            Kind::Choice(options.into_iter().map(Into::into).collect()),
        )
    }

    /// Ask for object locations without a heatmap.
    pub fn points(text: impl Into<String>) -> Self {
        Self::anonymous(text, Kind::Points { heatmap: false })
    }

    /// Ask for bounding boxes without a heatmap.
    pub fn boxes(text: impl Into<String>) -> Self {
        Self::anonymous(text, Kind::Boxes { heatmap: false })
    }

    /// Ask whether an event happened.
    pub fn moment(text: impl Into<String>) -> Self {
        Self::anonymous(text, Kind::Moment)
    }

    /// Specify the identifier returned with each answer.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = id.into();
        self
    }

    /// Enable heatmap output for points and boxes.
    #[must_use]
    pub fn with_heatmap(mut self) -> Self {
        if let Kind::Points { heatmap } | Kind::Boxes { heatmap } = &mut self.kind {
            *heatmap = true;
        }
        self
    }
}

impl From<&str> for StreamConfig {
    fn from(text: &str) -> Self {
        Question::yes_no(text).into()
    }
}

impl From<String> for StreamConfig {
    fn from(text: String) -> Self {
        Question::yes_no(text).into()
    }
}

impl From<Question> for StreamConfig {
    fn from(question: Question) -> Self {
        vec![question].into()
    }
}

impl From<Vec<Question>> for StreamConfig {
    fn from(mut questions: Vec<Question>) -> Self {
        // Reserve even IDs that appear after an anonymous question.
        let reserved: HashSet<_> = questions
            .iter()
            .filter(|q| !q.id.is_empty())
            .map(|q| q.id.clone())
            .collect();
        let mut next = 1usize;
        for q in questions.iter_mut().filter(|q| q.id.is_empty()) {
            loop {
                let id = format!("q{next}");
                next += 1;
                if !reserved.contains(&id) {
                    q.id = id;
                    break;
                }
            }
        }
        Self {
            questions,
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span03::{SpanClient, SpanError};
    use serde_json::json;

    #[test]
    fn watch_questions() {
        let cfg = StreamConfig::from(vec![
            Question::yes_no("Anyone?"),
            Question::count("How many?").with_id("people"),
            Question::choice("Color?", ["red", "green"]),
            Question::points("Lights?").with_id("q1"),
            Question::boxes("Cars?").with_heatmap(),
            Question::moment("Did it stop?").with_id("q3"),
        ]);
        cfg.validate().unwrap();
        assert_eq!(
            serde_json::to_value(cfg).unwrap(),
            json!({
                "model":"span-03", "res":640, "questions":[
                    {"id":"q2","text":"Anyone?","type":"yes_no"},
                    {"id":"people","text":"How many?","type":"count"},
                    {"id":"q4","text":"Color?","type":{"choice":["red","green"]}},
                    {"id":"q1","text":"Lights?","type":{"points":{"heatmap":false}}},
                    {"id":"q5","text":"Cars?","type":{"boxes":{"heatmap":true}}},
                    {"id":"q3","text":"Did it stop?","type":"moment"}
                ]
            })
        );
        assert_eq!(
            Question::points("?").with_heatmap().kind,
            Kind::Points { heatmap: true }
        );
        assert_eq!(Question::boxes("?").kind, Kind::Boxes { heatmap: false });
        assert_eq!(
            StreamConfig::from("Open?"),
            StreamConfig::from(String::from("Open?"))
        );
    }

    #[tokio::test]
    async fn invalid_watch_questions() {
        let client = SpanClient::new("test", Some("http://localhost")).unwrap();
        for config in [
            StreamConfig::from("  "),
            vec![].into(),
            Question::count("").into(),
            Question::yes_no("?").with_id(" ").into(),
            vec![
                Question::points("?").with_id("a"),
                Question::boxes("?").with_id("a"),
            ]
            .into(),
            Question::choice("?", ["a"]).into(),
            Question::choice("?", ["a", " "]).into(),
            Question::choice("?", ["a", "a"]).into(),
            StreamConfig {
                questions: vec![Question::yes_no("Explicit configs still require IDs")],
                ..Default::default()
            },
        ] {
            assert!(matches!(
                client.watch("unused.mp4", config, |_| true).await,
                Err(SpanError::InvalidConfig(_))
            ));
        }
    }
}
