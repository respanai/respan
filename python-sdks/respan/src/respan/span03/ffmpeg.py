"""Shared libvpx output options for raw frames, capture and file encoding."""


def vp9_output(keyint: int, *, streaming: bool = True, threads: int | None = None) -> list[str]:
    args = ["-c:v", "libvpx-vp9", "-g", str(keyint), "-deadline", "realtime", "-cpu-used", "8"]
    if threads is not None:
        args += ["-threads", str(threads)]
    if streaming:
        args += [
            "-pix_fmt",
            "yuv420p",
            "-lag-in-frames",
            "0",
            "-auto-alt-ref",
            "0",
            "-flush_packets",
            "1",
        ]
    else:
        args += ["-keyint_min", str(keyint)]
    return [*args, "-f", "ivf", "pipe:1" if streaming else "-"]
