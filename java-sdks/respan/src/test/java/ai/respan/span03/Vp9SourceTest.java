package ai.respan.span03;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.io.IOException;

import static org.junit.jupiter.api.Assertions.*;

class Vp9SourceTest {
    @Test
    void validatesInputBeforeStartingCapture() {
        assertThrows(IllegalArgumentException.class, () -> new Vp9Source(""));
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "RESPAN_TEST_VIDEO", matches = ".+")
    void captureFile() throws IOException {
        for (var backend : Vp9Source.Backend.values()) {
            try (var source = new Vp9Source(System.getenv("RESPAN_TEST_VIDEO"), backend, 5, 640, 10)) {
                assertEquals(backend == Vp9Source.Backend.FFMPEG
                        ? Vp9Source.Backend.FFMPEG : Vp9Source.Backend.GSTREAMER, source.backend());
                assertTrue(Vp9.isKeyframe(source.nextFrame()));
                int frames = 1;
                while (source.nextFrame() != null) {
                    frames++;
                }
                assertEquals(10, frames);
            }
        }
    }
}
