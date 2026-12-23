package ai.respan.span03;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

final class TestSupport {
    static final double TOLERANCE = 1e-6;

    private TestSupport() {}

    static Path resolveSpecRoot() {
        Path direct = Path.of("spec");
        if (Files.isDirectory(direct)) {
            return direct.toAbsolutePath().normalize();
        }
        Path parent = Path.of("../../tests/models/spec");
        if (Files.isDirectory(parent)) {
            return parent.toAbsolutePath().normalize();
        }
        throw new AssertionError("Cannot locate spec/ directory from cwd " + Path.of("").toAbsolutePath());
    }

    static byte[] fromHex(String hex) {
        if (hex == null || hex.isEmpty()) {
            return new byte[0];
        }
        if (hex.length() % 2 != 0) {
            throw new AssertionError("odd hex length: " + hex);
        }
        byte[] out = new byte[hex.length() / 2];
        for (int i = 0; i < out.length; i++) {
            int hi = Character.digit(hex.charAt(i * 2), 16);
            int lo = Character.digit(hex.charAt(i * 2 + 1), 16);
            out[i] = (byte) ((hi << 4) | lo);
        }
        return out;
    }

    static String toHex(byte[] bytes) {
        StringBuilder sb = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) {
            sb.append(String.format("%02x", b & 0xFF));
        }
        return sb.toString();
    }

    static List<Long> toLongList(List<Object> raw) {
        List<Long> out = new ArrayList<>(raw.size());
        for (Object o : raw) {
            out.add(Json.asLong(o));
        }
        return out;
    }

    static boolean sameJson(Object actual, Object expected) {
        if (actual == null && expected == null) return true;
        if (actual == null || expected == null) return false;
        if (actual instanceof Number na && expected instanceof Number nb) {
            return Math.abs(na.doubleValue() - nb.doubleValue()) <= TOLERANCE;
        }
        if (actual instanceof double[] da) {
            List<Object> la = new ArrayList<>(da.length);
            for (double d : da) la.add(d);
            return sameJson(la, expected);
        }
        if (expected instanceof double[] db) {
            List<Object> lb = new ArrayList<>(db.length);
            for (double d : db) lb.add(d);
            return sameJson(actual, lb);
        }
        if (actual instanceof List<?> la && expected instanceof List<?> lb) {
            if (la.size() != lb.size()) return false;
            for (int i = 0; i < la.size(); i++) {
                if (!sameJson(la.get(i), lb.get(i))) return false;
            }
            return true;
        }
        if (actual instanceof Map<?, ?> ma && expected instanceof Map<?, ?> mb) {
            if (ma.size() != mb.size()) return false;
            for (Map.Entry<?, ?> e : mb.entrySet()) {
                if (!ma.containsKey(e.getKey())) return false;
                if (!sameJson(ma.get(e.getKey()), e.getValue())) return false;
            }
            return true;
        }
        return actual.equals(expected);
    }
}
