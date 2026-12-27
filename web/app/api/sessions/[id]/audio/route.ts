import fs from "node:fs";
import { pcmPath } from "@/lib/db";

// The consultation recording as a WAV file (header + the stored 16 kHz 16-bit PCM),
// with Range support so the audio player can seek.
export async function GET(request: Request, ctx: RouteContext<"/api/sessions/[id]/audio">) {
  const id = Number((await ctx.params).id);
  let size: number;
  try {
    size = fs.statSync(pcmPath(id)).size;
  } catch {
    return new Response("no recording", { status: 404 });
  }
  const header = wavHeader(size);
  const total = header.length + size;
  const download = new URL(request.url).searchParams.has("download");
  const headers: Record<string, string> = {
    "Content-Type": "audio/wav",
    "Accept-Ranges": "bytes",
    "Cache-Control": "no-store",
    ...(download ? { "Content-Disposition": `attachment; filename="consultation_${id}.wav"` } : {}),
  };

  const range = /bytes=(\d*)-(\d*)/.exec(request.headers.get("range") ?? "");
  let start = 0;
  let end = total - 1;
  if (range) {
    start = range[1] ? Number(range[1]) : Math.max(0, total - Number(range[2]));
    end = range[1] && range[2] ? Math.min(Number(range[2]), total - 1) : total - 1;
    if (start >= total || start > end) {
      return new Response(null, { status: 416, headers: { "Content-Range": `bytes */${total}` } });
    }
  }

  const parts: Buffer[] = [];
  if (start < header.length) parts.push(header.subarray(start, Math.min(end + 1, header.length)));
  if (end >= header.length) {
    const from = Math.max(0, start - header.length);
    const len = end - header.length + 1 - from;
    const buf = Buffer.alloc(len);
    const fd = fs.openSync(pcmPath(id), "r");
    try {
      fs.readSync(fd, buf, 0, len, from);
    } finally {
      fs.closeSync(fd);
    }
    parts.push(buf);
  }
  const body = Buffer.concat(parts);
  headers["Content-Length"] = String(body.length);
  if (range) headers["Content-Range"] = `bytes ${start}-${end}/${total}`;
  return new Response(body, { status: range ? 206 : 200, headers });
}

function wavHeader(dataBytes: number) {
  const h = Buffer.alloc(44);
  h.write("RIFF", 0);
  h.writeUInt32LE(36 + dataBytes, 4);
  h.write("WAVE", 8);
  h.write("fmt ", 12);
  h.writeUInt32LE(16, 16); // fmt chunk size
  h.writeUInt16LE(1, 20); // PCM
  h.writeUInt16LE(1, 22); // mono
  h.writeUInt32LE(16000, 24);
  h.writeUInt32LE(32000, 28); // byte rate
  h.writeUInt16LE(2, 32); // block align
  h.writeUInt16LE(16, 34); // bits per sample
  h.write("data", 36);
  h.writeUInt32LE(dataBytes, 40);
  return h;
}
