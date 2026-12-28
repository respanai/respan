//! Discover a local media worker, or install the archive matching this SDK.
//! Downloads use a dedicated HTTP client with no gateway credentials.
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Read},
    path::{Path, PathBuf},
    time::Duration,
};

const VERSION: &str = "0.1.0-alpha.11";
const EXE: &str = if cfg!(windows) {
    "openwatch-gst-vp9.exe"
} else {
    "openwatch-gst-vp9"
};
const MAX_ZIP: usize = 128 << 20;
const MAX_UNPACKED: u64 = 512 << 20;

fn executable(path: &Path) -> bool {
    let Ok(meta) = path.metadata() else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return false;
        }
    }
    meta.is_file() && meta.len() > 0
}

pub(crate) async fn worker() -> io::Result<PathBuf> {
    if let Some(value) = ["RESPAN_MEDIA_BIN", "OPENWATCH_MEDIA_BIN"]
        .iter()
        .find_map(|key| env::var_os(key).filter(|v| !v.is_empty()))
    {
        return Ok(value.into());
    }
    if let Some(path) = env::var_os("PATH").and_then(|paths| {
        env::split_paths(&paths)
            .filter(|p| p.is_absolute())
            .map(|p| p.join(EXE))
            .find(|p| executable(p))
    }) {
        return Ok(path);
    }
    let unsupported = || io::Error::other("unsupported media platform, set RESPAN_MEDIA_BIN");
    let os = match env::consts::OS {
        "windows" => "win32",
        "macos" => "darwin",
        "linux" => "linux",
        _ => return Err(unsupported()),
    };
    let arch = match env::consts::ARCH {
        "aarch64" => "arm64",
        "x86_64" => "x64",
        _ => return Err(unsupported()),
    };
    let platform = format!("{os}-{arch}");
    let root = dirs::cache_dir()
        .ok_or_else(|| io::Error::other("no user cache directory"))?
        .join("respan/media")
        .join(VERSION)
        .join(&platform);
    let path = root.join("bin").join(EXE);
    if executable(&path) {
        return Ok(path);
    }
    if ["RESPAN_MEDIA_OFFLINE", "OPENWATCH_MEDIA_OFFLINE"]
        .iter()
        .any(|key| env::var(key).as_deref() == Ok("1"))
    {
        return Err(io::Error::other(
            "media unavailable offline, set RESPAN_MEDIA_BIN",
        ));
    }
    let base = format!("https://github.com/respanai/openwatch/releases/download/v{VERSION}");
    let name = format!("openwatch-media-{VERSION}-{platform}.zip");
    let http = reqwest::Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::limited(5))
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(io::Error::other)?;
    let sums = download(&http, &format!("{base}/SHA256SUMS"), 1 << 20).await?;
    let expected = checksum(&sums, &name)?;
    let payload = download(&http, &format!("{base}/{name}"), MAX_ZIP).await?;
    tokio::task::spawn_blocking(move || install(payload, &expected, &root)).await??;
    Ok(path)
}

async fn download(http: &reqwest::Client, url: &str, limit: usize) -> io::Result<Vec<u8>> {
    let failed =
        || io::Error::other("media download failed, set RESPAN_MEDIA_BIN to use a local worker");
    let mut response = http.get(url).send().await.map_err(|_| failed())?;
    if response.status() != 200 {
        return Err(failed());
    }
    let mut data = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| failed())? {
        if chunk.len() > limit - data.len() {
            return Err(io::Error::other("oversized media download"));
        }
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

fn checksum(sums: &[u8], asset: &str) -> io::Result<String> {
    let mut found = None;
    for line in std::str::from_utf8(sums).map_err(io::Error::other)?.lines() {
        let mut cols = line.split_whitespace();
        if let (Some(hash), Some(name), None) = (cols.next(), cols.next(), cols.next()) {
            if name.strip_prefix('*').unwrap_or(name) == asset {
                if found.is_some()
                    || hash.len() != 64
                    || !hash.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return Err(io::Error::other("invalid media checksum"));
                }
                found = Some(hash.to_ascii_lowercase());
            }
        }
    }
    found.ok_or_else(|| io::Error::other("missing media checksum"))
}

fn install(payload: Vec<u8>, expected: &str, root: &Path) -> io::Result<()> {
    if format!("{:x}", Sha256::digest(&payload)) != expected {
        return Err(io::Error::other("media checksum mismatch"));
    }
    let mut archive = zip::ZipArchive::new(io::Cursor::new(payload)).map_err(io::Error::other)?;
    if archive.len() > 4096 {
        return Err(io::Error::other("too many media files"));
    }
    let parent = root
        .parent()
        .ok_or_else(|| io::Error::other("invalid cache path"))?;
    fs::create_dir_all(parent)?;
    let tmp = tempfile::tempdir_in(parent)?;
    let mut remaining = MAX_UNPACKED;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(io::Error::other)?;
        let name = entry.name().map_err(io::Error::other)?;
        if !entry.is_file()
            || entry.is_symlink()
            || !name.starts_with("bin/")
            || name.contains(['\\', ':'])
            || name.split('/').any(|s| matches!(s, "" | "." | ".."))
            || entry.size() > remaining
        {
            return Err(io::Error::other("invalid media archive entry"));
        }
        let path = tmp.path().join(
            entry
                .enclosed_name()
                .ok_or_else(|| io::Error::other("invalid media path"))?,
        );
        fs::create_dir_all(path.parent().unwrap())?;
        let mut file = fs::File::create_new(&path)?;
        let n = io::copy(&mut (&mut entry).take(remaining + 1), &mut file)?;
        if n != entry.size() || n > remaining {
            return Err(io::Error::other("invalid media entry size"));
        }
        remaining -= n;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(
                if path.file_name() == Some(EXE.as_ref()) {
                    0o700
                } else {
                    0o600
                },
            ))?;
        }
    }
    if !executable(&tmp.path().join("bin").join(EXE)) {
        return Err(io::Error::other("missing media worker"));
    }
    if let Err(e) = fs::rename(tmp.path(), root) {
        // Concurrent callers can race to install the same verified version.
        if !executable(&root.join("bin").join(EXE)) {
            return Err(e);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Write};
    fn fixture(entry: &str) -> Vec<u8> {
        let mut archive = zip::ZipWriter::new(Cursor::new(Vec::new()));
        archive
            .start_file(entry, zip::write::SimpleFileOptions::default())
            .unwrap();
        archive.write_all(b"fixture").unwrap();
        archive.finish().unwrap().into_inner()
    }
    #[test]
    fn verified_media_install() {
        let asset = "runtime.zip";
        let bytes = fixture(&format!("bin/{EXE}"));
        let hash = format!("{:x}", Sha256::digest(&bytes));
        let sums = format!("{hash}  {asset}\n");
        assert_eq!(checksum(sums.as_bytes(), asset).unwrap(), hash);
        assert!(checksum(sums.as_bytes(), "other.zip").is_err());
        assert!(checksum(sums.repeat(2).as_bytes(), asset).is_err());
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("runtime");
        assert!(install(bytes.clone(), "wrong", &root).is_err());
        assert!(!root.exists());
        install(bytes.clone(), &hash, &root).unwrap();
        assert!(executable(&root.join("bin").join(EXE)));
        install(bytes, &hash, &root).unwrap();
    }
    #[test]
    fn reject_traversal() {
        let parent = tempfile::tempdir().unwrap();
        for name in ["bin/../../outside", "bin/../worker", "other/worker"] {
            let bytes = fixture(name);
            let hash = format!("{:x}", Sha256::digest(&bytes));
            assert!(install(bytes, &hash, &parent.path().join("runtime")).is_err());
        }
        assert!(!parent.path().join("outside").exists());
    }
}
