# Respan for Rust

Install with `cargo add respanai@0.1.0-alpha.3`. The library is named `respan`.
Set `RESPAN_API_KEY` in the environment. This example uses Tokio and sends a local video to Span-03.

```rust
use respan::Respan;

#[tokio::main]
async fn main() -> respan::Result<()> {
    let client = Respan::from_env()?;
    client.watch("wildlife.mp4", "Is an animal visible?", |frame| {
        println!("{:?}", frame.answers);
        true
    }).await?;
    Ok(())
}
```

See the [model client guide](https://github.com/respanai/respan/blob/main/contribution/model-clients.md)
for Gateway request formats, streaming input and optional local media capture.
