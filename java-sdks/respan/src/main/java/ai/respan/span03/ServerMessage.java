package ai.respan.span03;

import java.util.Map;

/** Validate the envelope once, before dispatching in any connection phase. */
record ServerMessage(String type, Map<String, Object> fields, Long ack, Drop drop) {
    record Drop(String reason, long count, Long seq) {}

    static ServerMessage parse(String text) {
        Map<String, Object> fields = Json.parseObject(text);
        String type = Json.asString(fields.get("type"));
        if (type == null || type.isEmpty()) {
            throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                    "server message missing string 'type'");
        }
        if ("error".equals(type)) {
            String detail = Json.asString(fields.get("message"));
            if (detail == null) detail = Json.asString(fields.get("error"));
            throw SpanException.fromServer(Json.asString(fields.get("code")),
                    detail != null ? detail : "server error message");
        }
        if ("ended".equals(type)) {
            Object reason = fields.get("reason");
            Object duration = fields.get("duration_s");
            if ((reason != null && !(reason instanceof String))
                    || (duration != null && Json.asDouble(duration) == null)) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                        "malformed server ended message");
            }
        }
        if ("ended".equals(type) && fields.get("reason") instanceof String reason) {
            switch (reason) {
                case "out_of_credits", "invalid", "model_error", "server_error", "buffer_full" ->
                    throw SpanException.fromServer(reason, "stream ended: " + reason);
            }
        }
        Long ack = null;
        if ("ack".equals(type)) {
            ack = Json.asLong(fields.get("seq"));
            if (ack == null || ack < 0L) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                        "server ack message missing valid seq");
            }
        }
        Drop drop = null;
        if ("dropped".equals(type)) {
            Long count = Json.asLong(fields.get("count"));
            if (count == null || count <= 0 || !(fields.get("reason") instanceof String reason)) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "invalid dropped notification");
            }
            Long seq = Json.asLong(fields.get("seq"));
            if (fields.containsKey("seq") && (seq == null || seq < 0 || seq == Long.MAX_VALUE || count != 1)) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "invalid sequenced drop");
            }
            drop = new Drop(reason, count, seq);
        }
        return new ServerMessage(type, fields, ack, drop);
    }

    long requireAck() {
        if (ack == null) {
            throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                    "expected initial server ack, got message type '" + type + "'");
        }
        return ack;
    }
}
