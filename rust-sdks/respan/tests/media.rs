//! The optional native worker test is run by tests/models/streams.sh.
use respan::span03::{Vp9Backend, Vp9Source, Vp9SourceOptions};
use respan::Respan;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[tokio::test]
#[ignore = "requires the local GStreamer worker and video fixture"]
async fn media_loopback() {
    let file = std::env::var("RESPAN_TEST_VIDEO").unwrap();
    let mut vp9 = Vp9Source::open(
        &file,
        Vp9SourceOptions {
            backend: Vp9Backend::Gstreamer,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let mut frames = 0;
    while vp9.next_frame().await.unwrap().is_some() {
        frames += 1;
    }
    assert_eq!(frames, 10);

    let (_server, client, base) = server();
    let camera = reqwest::get(format!("{base}/source/rtsp"))
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    for codec in ["h264", "h265", "mjpeg"] {
        let input = camera.replace("h264", codec);
        let mut n = 0;
        tokio::time::timeout(
            Duration::from_secs(20),
            client.watch(&input, "Here?", |_| {
                n += 1;
                true
            }),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(n, 2, "{codec}");
    }
}

#[tokio::test]
async fn watch_skips_numbered_drops_in_uploads() {
    let (_server, client, base) = server();
    for model in ["mock:dropped", "mock:large-dropped"] {
        let mut config = respan::span03::StreamConfig::from("Here?");
        config.model = model.into();
        let mut received = Vec::new();
        client
            .watch(&format!("{base}/source/clip.mp4"), config, |row| {
                received.push(row.seq);
                true
            })
            .await
            .unwrap();
        assert_eq!(received, [0, 1, 3, 4], "{model}");
    }
}

fn server() -> (Server, Respan, String) {
    let mut server = Server(
        Command::new("node")
            .args([
                "../../tests/models/spec/mock-server/server.mjs",
                "--port",
                "0",
            ])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut line = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let ready: serde_json::Value =
        serde_json::from_str(line.strip_prefix("READY ").unwrap()).unwrap();
    let base = ready["url"].as_str().unwrap();
    let client = Respan::new("test-key", Some(base)).unwrap();
    (server, client, base.to_owned())
}

#[tokio::test]
async fn watch_images() {
    let (_server, client, _) = server();
    for (question, expected) in [("sparse-watch", 1), ("silent-watch", 0)] {
        let mut got = 0;
        tokio::time::timeout(
            Duration::from_secs(5),
            client.watch_images(vec![b"BMFixture".to_vec(); 3], question, |r| {
                assert_eq!(r.seq, 0);
                assert_eq!(r.client_seq, Some(2));
                got += 1;
                true
            }),
        )
        .await
        .expect("sending stalled waiting for a result")
        .unwrap();
        assert_eq!(got, expected);
    }
}
