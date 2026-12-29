//! Upload large or unknown-length recordings a bounded part at a time.
use super::*;
use reqwest::Method;

#[derive(Deserialize)]
struct Upload {
    id: String,
    min_part_bytes: usize,
    max_parts: usize,
}
#[derive(Deserialize)]
struct Job {
    status: String,
}
#[derive(Deserialize)]
struct Page {
    data: Vec<serde_json::Value>,
    has_more: bool,
    next_after: u64,
}

impl SpanClient {
    pub(super) async fn upload_video(
        &self,
        mut source: Reader,
        query: &str,
        results: &mut Results<impl FnMut(FrameResult) -> bool>,
    ) -> Result<()> {
        let base = format!("{}/v1/streams/videos", self.base_url);
        let text = self
            .send_http_with_policy(Method::POST, || {
                self.http.post(format!("{base}/uploads?{query}"))
            })
            .await?;
        let upload: Upload = response_object(&text, "video upload")?;
        if upload.id.is_empty()
            || !upload
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            || !(1..=MAX_UNIT).contains(&upload.min_part_bytes)
            || upload.max_parts == 0
        {
            return Err(protocol("invalid upload parameters"));
        }
        let path = format!("{base}/uploads/{}", upload.id);
        for part in 1.. {
            let mut data = Vec::with_capacity(upload.min_part_bytes);
            (&mut source)
                .take(upload.min_part_bytes as u64)
                .read_to_end(&mut data)
                .await
                .map_err(io_err)?;
            if data.is_empty() {
                break;
            }
            if part > upload.max_parts {
                return Err(invalid("too many upload parts"));
            }
            let data = bytes::Bytes::from(data);
            self.send_http_with_policy(Method::PUT, || {
                self.http
                    .put(format!("{path}/parts/{part}"))
                    .header("Content-Type", "application/octet-stream")
                    .body(data.clone())
            })
            .await?;
            if data.len() < upload.min_part_bytes {
                break;
            }
        }
        self.send_http_with_policy(Method::POST, || self.http.post(format!("{path}:complete")))
            .await?;
        let job_url = format!("{base}/{}", upload.id);
        let mut after = 0;
        loop {
            let text = self
                .send_http_with_policy(Method::GET, || self.http.get(&job_url))
                .await?;
            let job: Job = response_object(&text, "video status")?;
            match job.status.as_str() {
                "done" | "processing" => {}
                "failed" => return Err(transport("video processing failed")),
                _ => return Err(protocol("invalid video status")),
            }
            loop {
                let text = self
                    .send_http_with_policy(Method::GET, || {
                        self.http
                            .get(format!("{job_url}/results?after={after}&limit=500"))
                    })
                    .await?;
                let page: Page = response_object(&text, "video results")?;
                if (!page.data.is_empty() || page.has_more) && page.next_after <= after {
                    return Err(protocol("invalid results cursor"));
                }
                for item in page.data {
                    if matches!(results.deliver(&item.to_string())?, Delivery::Stop) {
                        return Ok(());
                    }
                }
                after = page.next_after;
                if !page.has_more {
                    break;
                }
            }
            if job.status == "done" {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }
}
