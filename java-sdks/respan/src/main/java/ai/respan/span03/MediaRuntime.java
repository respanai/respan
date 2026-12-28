package ai.respan.span03;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.Locale;
import java.util.regex.Pattern;
import java.util.zip.ZipInputStream;

/** Resolve a worker without sending gateway credentials or camera URLs to the release host. */
final class MediaRuntime {
    private MediaRuntime() {}

    static String executable() throws IOException {
        String override = System.getenv("RESPAN_MEDIA_BIN");
        if (override == null || override.isBlank()) override = System.getenv("OPENWATCH_MEDIA_BIN");
        if (override != null && !override.isBlank()) return override;
        String os = System.getProperty("os.name").toLowerCase(Locale.ROOT);
        String exe = "openwatch-gst-vp9" + (os.startsWith("windows") ? ".exe" : "");
        String path = System.getenv("PATH");
        if (path != null) {
            for (String part : path.split(Pattern.quote(File.pathSeparator))) {
                if (part.isEmpty()) continue;
                Path worker = Path.of(part, exe);
                if (Files.isRegularFile(worker) && Files.isExecutable(worker)) return worker.toAbsolutePath().toString();
            }
        }
        String platform = os.startsWith("windows") ? "win32" : os.startsWith("mac") ? "darwin"
                : os.startsWith("linux") ? "linux" : null;
        String cpu = switch (System.getProperty("os.arch").toLowerCase(Locale.ROOT)) {
            case "x86_64", "amd64" -> "x64";
            case "aarch64", "arm64" -> "arm64";
            default -> null;
        };
        if (platform == null || cpu == null) throw new IOException("unsupported platform, set RESPAN_MEDIA_BIN");
        String version = "0.1.0-alpha.11";
        String asset = "openwatch-media-" + version + "-" + platform + "-" + cpu;
        Path root = Path.of(System.getProperty("user.home"), ".cache", "respan");
        Path target = root.resolve(asset);
        Path executable = target.resolve("bin").resolve(exe);
        if (Files.isRegularFile(executable) && Files.isExecutable(executable)) return executable.toString();
        if ("1".equals(System.getenv("RESPAN_MEDIA_OFFLINE")) || "1".equals(System.getenv("OPENWATCH_MEDIA_OFFLINE")))
            throw new IOException("media offline and unavailable, set RESPAN_MEDIA_BIN");
        Files.createDirectories(root);
        Path temp = Files.createTempDirectory(root, ".media-");
        try {
            URI base = URI.create("https://github.com/respanai/openwatch/releases/download/v" + version + "/");
            var client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL)
                    .connectTimeout(Duration.ofSeconds(15)).build();
            String name = asset + ".zip";
            String hash;
            try (var in = download(client, base.resolve("SHA256SUMS"))) {
                hash = checksum(new String(Watch.bounded(in, 1 << 20), java.nio.charset.StandardCharsets.UTF_8), name);
            }
            Path archive = temp.resolve(name);
            var digest = MessageDigest.getInstance("SHA-256");
            try (var in = download(client, base.resolve(name));
                 var out = new DigestOutputStream(Files.newOutputStream(archive), digest)) {
                copy(in, out, 128L << 20);
            }
            if (!hash.equalsIgnoreCase(HexFormat.of().formatHex(digest.digest())))
                throw new IOException("media checksum mismatch");
            extract(archive, temp);
            Files.delete(archive);
            Path binary = temp.resolve("bin").resolve(exe);
            if (!Files.isRegularFile(binary) || (!platform.equals("win32") && !binary.toFile().setExecutable(true, true)))
                throw new IOException("missing or non-executable media worker");
            try {
                Files.move(temp, target, StandardCopyOption.ATOMIC_MOVE);
            } catch (IOException concurrent) {
                if (!Files.isRegularFile(executable) || !Files.isExecutable(executable)) throw concurrent;
            }
            return executable.toString();
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new IOException("media download interrupted", interrupted);
        } catch (NoSuchAlgorithmException impossible) {
            throw new IOException(impossible);
        } finally {
            if (Files.exists(temp)) {
                try (var tree = Files.walk(temp)) {
                    for (Path entry : tree.sorted(Comparator.reverseOrder()).toList()) Files.deleteIfExists(entry);
                }
            }
        }
    }

    private static InputStream download(HttpClient client, URI url) throws IOException, InterruptedException {
        var req = HttpRequest.newBuilder(url).timeout(Duration.ofMinutes(3)).build();
        var reply = client.send(req, HttpResponse.BodyHandlers.ofInputStream());
        if (reply.statusCode() == 200) return timedBody(reply.body(), Duration.ofMinutes(3));
        reply.body().close();
        throw new IOException("media download failed (HTTP " + reply.statusCode() + ")");
    }

    // With ofInputStream the JDK 17 request timeout ends at the response
    // headers. Close a stalled body too, including chunked responses.
    static InputStream timedBody(InputStream body, Duration timeout) {
        var deadline = new java.util.Timer("respan-download-timeout", true);
        deadline.schedule(new java.util.TimerTask() {
            @Override public void run() {
                try { body.close(); } catch (IOException ignored) { /* read reports the failure */ }
                finally { deadline.cancel(); }
            }
        }, timeout.toMillis());
        return new java.io.FilterInputStream(body) {
            @Override public void close() throws IOException {
                deadline.cancel();
                super.close();
            }
        };
    }

    static String checksum(String sums, String asset) throws IOException {
        String result = null;
        for (String line : sums.split("\\R")) {
            var parts = line.split("\\s+", 2);
            if (parts.length == 2 && (asset.equals(parts[1]) || ("*" + asset).equals(parts[1]))) {
                if (result != null || !parts[0].matches("[0-9a-fA-F]{64}")) throw new IOException("invalid checksum");
                result = parts[0];
            }
        }
        if (result == null) throw new IOException("missing media checksum");
        return result;
    }

    private static long copy(InputStream in, OutputStream out, long left) throws IOException {
        byte[] buffer = new byte[65536];
        for (int size; (size = in.read(buffer)) != -1;) {
            if ((left -= size) < 0) throw new IOException("media archive too large");
            out.write(buffer, 0, size);
        }
        return left;
    }

    static void extract(Path archive, Path target) throws IOException {
        long remaining = 512L << 20;
        int count = 0;
        try (var zip = new ZipInputStream(Files.newInputStream(archive))) {
            for (var entry = zip.getNextEntry(); entry != null; entry = zip.getNextEntry()) {
                String name = entry.getName();
                if (++count > 4096 || !name.startsWith("bin/") || name.contains("..")
                        || name.contains(":") || name.contains("\\") || name.length() > 1024)
                    throw new IOException("invalid media archive entry");
                Path output = target.resolve(name).normalize();
                if (!output.startsWith(target.resolve("bin"))) throw new IOException("unsafe archive entry");
                if (entry.isDirectory()) {
                    remaining = copy(zip, OutputStream.nullOutputStream(), remaining);
                    continue;
                }
                Files.createDirectories(output.getParent());
                try (var out = Files.newOutputStream(output, StandardOpenOption.CREATE_NEW)) {
                    remaining = copy(zip, out, remaining);
                }
            }
        }
    }
}
