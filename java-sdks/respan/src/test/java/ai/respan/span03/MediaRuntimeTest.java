package ai.respan.span03;

import static org.junit.jupiter.api.Assertions.*;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class MediaRuntimeTest {
    @Test
    void stalledDownloadClosesAfterHeaders() throws Exception {
        var closed = new java.util.concurrent.CountDownLatch(1);
        var stream = new java.io.ByteArrayInputStream(new byte[0]) {
            @Override public void close() { closed.countDown(); }
        };
        try (var body = MediaRuntime.timedBody(stream, java.time.Duration.ofMillis(10))) {
            assertNotNull(body);
            assertTrue(closed.await(2, java.util.concurrent.TimeUnit.SECONDS));
        }
    }

    @Test
    void checksumRequiresUniqueExactName() throws IOException {
        String hash = "a".repeat(64);
        String line = hash + "  runtime.zip\n";
        assertEquals(hash, MediaRuntime.checksum(line, "runtime.zip"));
        assertThrows(IOException.class, () -> MediaRuntime.checksum(line, "time.zip"));
        assertThrows(IOException.class, () -> MediaRuntime.checksum(line + line, "runtime.zip"));
    }

    @Test
    void extractOnlyFilesUnderBin(@TempDir Path dir) throws IOException {
        Path zip = dir.resolve("media.zip");
        for (String name : new String[]{"bin/../outside", "bin/..\\outside", "bin/C:/outside", "/bin/file", "bad/file"}) {
            archive(zip, name);
            assertThrows(IOException.class, () -> MediaRuntime.extract(zip, dir));
        }
        archive(zip, "bin/worker");
        MediaRuntime.extract(zip, dir);
        assertArrayEquals(new byte[]{42}, Files.readAllBytes(dir.resolve("bin/worker")));
        assertThrows(IOException.class, () -> MediaRuntime.extract(zip, dir));
    }

    private static void archive(Path zip, String name) throws IOException {
        try (var out = new ZipOutputStream(Files.newOutputStream(zip))) {
            out.putNextEntry(new ZipEntry(name));
            out.write(42);
        }
    }

    @Test
    void imageFormats() {
        for (String magic : new String[]{"\377\330\377", "\211PNG\r\n\032\n", "RIFF0000WEBP",
                "GIF87a", "GIF89a", "BM", "II*\0", "MM\0*", "0000ftypavif", "0000ftypheic", "0000ftypmif1"}) {
            assertTrue(Watch.image(magic.getBytes(java.nio.charset.StandardCharsets.ISO_8859_1)), magic);
        }
        for (String magic : new String[]{"RIFF0000AVI ", "0000ftypisom", "0000ftypmp42"})
            assertFalse(Watch.image(magic.getBytes(java.nio.charset.StandardCharsets.ISO_8859_1)));
    }
}
