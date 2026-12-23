use respan::{Error, Respan};
use serde_json::json;
#[tokio::main]
async fn main() -> respan::Result<()> {
    let c = Respan::from_env()?;
    for (e, body) in [
        (
            c.chat().completions(),
            json!({"model":"test","messages":[{"role":"user","content":"hello"}],"max_tokens":8}),
        ),
        (c.responses(), json!({"model":"test","input":"a"})),
        (
            c.messages(),
            json!({"model":"test","messages":[{"role":"user","content":"hello"}],"max_tokens":8}),
        ),
    ] {
        assert_eq!(e.create(body.clone()).await?["ok"], true);
        let mut rows = vec![];
        e.stream(body, |v| {
            rows.push(v);
            true
        })
        .await?;
        assert_eq!(rows, vec![json!({"n":1,"text":"你好"}), json!({"n":2})]);
    }
    let body = json!({"model":"gemini","contents":[{"role":"user","parts":[{"text":"hello"}]}]});
    assert_eq!(c.models().generate_content(body.clone()).await?["ok"], true);
    let mut rows = vec![];
    c.models()
        .generate_content_stream(body, |v| {
            rows.push(v);
            true
        })
        .await?;
    assert_eq!(rows, vec![json!({"n":1,"text":"你好"}), json!({"n":2})]);
    assert!(matches!(
        c.responses().create(json!({"model":"reject"})).await,
        Err(Error::Gateway { status: 429, .. })
    ));
    let mut count = 0;
    c.watch(&std::env::var("VIDEO").unwrap(), "Here?", |_| {
        count += 1;
        true
    })
    .await?;
    assert_eq!(count, 82);
    Ok(())
}
