// Loopback RTSP/1.0 fixture. No codecs or external camera needed.
import { createServer } from "node:net";
const cameras = createServer((socket) => {
  socket.setTimeout(10000, () => socket.destroy());
  socket.on("error", () => socket.destroy());
  let pending = "";
  socket.on("data", (chunk) => {
    pending += chunk;
    if (pending.length > 16384) return socket.destroy();
    const cut = pending.indexOf("\r\n\r\n");
    if (cut < 0) return;
    const req = pending.slice(0, cut);
    pending = pending.slice(cut + 4);
    const [verb, path] = req.split(" ");
    const jpg = path.includes("mjpeg");
    const hevc = path.includes("h265");
    const url = cameraURL().replace(
      "/h264",
      path.includes("disconnect")
        ? "/h264-disconnect"
        : jpg
          ? "/mjpeg"
          : hevc
            ? "/h265"
            : "/h264",
    );
    const headers = [
      "RTSP/1.0 200 OK",
      "CSeq: " + req.match(/CSeq: *(\d+)/i)?.[1],
    ];
    let body = "";
    if (verb === "OPTIONS")
      headers.push("Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN");
    if (verb === "DESCRIBE") {
      headers.push(
        "Content-Type: application/sdp",
        "Content-Base: " + url + "/",
      );
      body = [
        "v=0",
        "o=- 1 1 IN IP4 127.0.0.1",
        "s=mock",
        "t=0 0",
        "a=control:*",
        "m=video 0 RTP/AVP 96",
        "a=rtpmap:96 " + (jpg ? "JPEG" : hevc ? "H265" : "H264") + "/90000",
        jpg
          ? "a=framerate:5"
          : "a=fmtp:96 " +
            (hevc
              ? "sprop-vps=QAEMAf//AWAAAAMAkAAAAwAAAwAeugJA;sprop-sps=QgEBAWAAAAMAkAAAAwAAAwAeoBQgYWW6SkwvAWgIAAADAAgAAAMAKEA=;sprop-pps=RAHAcYMS"
              : "packetization-mode=1;sprop-parameter-sets=Z0LACtoKNsBEAAADAAQAAAMAKjxImoA=,aM4PyA=="),
        "a=control:trackID=0",
        "",
      ].join("\r\n");
    }
    if (verb === "SETUP")
      headers.push("Transport: RTP/AVP/TCP;unicast;interleaved=0-1");
    if (verb === "SETUP" || verb === "PLAY")
      headers.push("Session: 12345678;timeout=60");
    if (verb === "PLAY")
      headers.push("RTP-Info: url=" + url + "/trackID=0;seq=1;rtptime=90000");
    socket.write(
      [...headers, "Content-Length: " + body.length, "", body].join("\r\n"),
    );
    if (verb !== "PLAY") return;
    const payloads = jpg
      ? [
          "000000000132140cc5a28a2bcb3ef028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028",
          "000000500132140ca28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a00",
          "000000000132140cc5a28a2bcb3ef028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a0028a28a00",
        ]
      : hevc
        ? [
            "620194add93920c7a7ff86abffba",
            "620154e29775b23ef0f7a412c46ebe7107275c32d0",
            "0201d0097881db558b06dc0047c000ab80",
          ]
        : [
            "7c8588843a118a000218f1c00040f63800087949c9c9c9",
            "7c45c9c9c9c9c9d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75d75e",
            "419a2011a07b",
          ];
    for (const [i, nal] of payloads.entries()) {
      const packet = Buffer.from(
        "2400000080e000000000000012345678" + nal,
        "hex",
      );
      packet.writeUInt16BE(packet.length - 4, 2);
      if (i === 0) packet[5] = 96;
      packet.writeUInt16BE(i + 1, 6);
      packet.writeUInt32BE(i === 2 ? 108000 : 90000, 8);
      socket.write(packet);
    }
    // RTCP BYE ends a finite replay cleanly. A bare TCP disconnect is an error.
    if (!path.includes("disconnect")) {
      setTimeout(
        () => socket.write(Buffer.from("2401000881cb000112345678", "hex")),
        300,
      );
    }
    setTimeout(() => socket.end(), 1200);
  });
});
export function cameraURL() {
  return "rtsp://127.0.0.1:" + cameras.address().port + "/h264";
}
export function startCamera() {
  return new Promise((resolve) => cameras.listen(0, "127.0.0.1", resolve));
}
