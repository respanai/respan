package ai.respan.span03;

import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class InputWindowTest {
    @Test
    void defaultOneUnitAndStrictNegotiation() {
        var legacy = InputWindow.negotiate(Map.of());
        assertEquals(0L, legacy.reserve(1));
        assertFalse(legacy.fits(1));
        legacy.acknowledge(1L);
        assertTrue(legacy.empty());

        for (String hello : new String[]{
                "{\"input_window\":8}", "{\"input_window_bytes\":16777216}",
                "{\"input_window\":null,\"input_window_bytes\":null}",
                "{\"input_window\":8.0,\"input_window_bytes\":16777216}",
                "{\"input_window\":0,\"input_window_bytes\":16777216}",
                "{\"input_window\":33,\"input_window_bytes\":16777216}",
                "{\"input_window\":8,\"input_window_bytes\":16777215}",
                "{\"input_window\":8,\"input_window_bytes\":33554433}"}) {
            var error = assertThrows(SpanException.class, () -> InputWindow.negotiate(Json.parseObject(hello)));
            assertEquals(SpanException.ErrorCode.PROTOCOL, error.code());
        }
    }

    @Test
    void cumulativeAcksReleaseOnlyAcknowledgedPayloadBytesAndSlots() {
        var window = InputWindow.negotiate(Map.of("input_window", 8L, "input_window_bytes", 16777216L));
        assertTrue(window.fits(Watch.LIMIT));
        assertEquals(0L, window.reserve(Watch.LIMIT - 10));
        assertEquals(1L, window.reserve(3));
        assertEquals(2L, window.reserve(7));
        assertFalse(window.fits(1));
        window.acknowledge(2L);
        assertTrue(window.fits(Watch.LIMIT - 7));
        assertFalse(window.fits(Watch.LIMIT - 6));
        for (int i = 3; i < 10; i++) assertEquals(i, window.reserve(1));
        assertFalse(window.fits(1));
        for (Object bad : new Object[]{null, "3", 3.0, 1L, 2L, 11L})
            assertThrows(SpanException.class, () -> window.acknowledge(bad));
        window.acknowledge(10L);
        assertTrue(window.empty());
        assertTrue(window.fits(Watch.LIMIT));
    }
}
