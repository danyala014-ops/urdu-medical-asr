import fs from "node:fs";
import { AsrDown, asrFetch } from "@/lib/asr";
import { db, getSession, pcmPath, type Role, type Utterance } from "@/lib/db";

type AsrUtterance = { text: string; role: Role | null; score: number | null; terms: string[]; start_s: number; end_s: number };

const insert = db.prepare(
  "INSERT INTO utterances (session_id, role, text, score, terms, start_s, end_s) VALUES (?, ?, ?, ?, ?, ?, ?)",
);

/**
 * audio: a chunk of microphone audio (raw float32, 16 kHz mono) -> appended to the consultation's
 *        recording and passed to the speech server; returns the lines it finished.
 * flush: finish the line in progress (Pause).   end: flush and close the stream.
 */
export async function POST(request: Request, ctx: RouteContext<"/api/sessions/[id]/stream/[sid]/[action]">) {
  const { id: idParam, sid, action } = await ctx.params;
  const id = Number(idParam);
  const session = getSession(id);
  if (!session) return Response.json({ error: "consultation not found" }, { status: 404 });
  if (!["audio", "flush", "end"].includes(action) || !/^[0-9a-f]{32}$/.test(sid)) {
    return Response.json({ error: "not found" }, { status: 404 });
  }

  const body = action === "audio" ? Buffer.from(await request.arrayBuffer()) : Buffer.alloc(0);
  if (body.length) appendPcm(id, body);

  try {
    const res = await asrFetch(`/stream/${sid}/${action}`, { method: "POST", body });
    const saved: Utterance[] = (res.utterances as AsrUtterance[]).map((u) => {
      const start = session.stream_offset_s + u.start_s;
      const end = session.stream_offset_s + u.end_s;
      const terms = JSON.stringify(u.terms ?? []);
      const row = insert.run(id, u.role, u.text, u.score, terms, start, end);
      return { id: Number(row.lastInsertRowid), session_id: id, ...u, terms: u.terms ?? [], start_s: start, end_s: end };
    });
    return Response.json({ utterances: saved, speaking: res.speaking });
  } catch (e) {
    return Response.json({ error: (e as Error).message }, { status: e instanceof AsrDown ? 503 : 500 });
  }
}

/** float32 [-1, 1] -> 16-bit PCM appended to data/audio/session_<id>.pcm */
function appendPcm(id: number, body: Buffer) {
  const n = Math.floor(body.length / 4);
  const pcm = Buffer.alloc(n * 2);
  for (let i = 0; i < n; i++) {
    const v = Math.max(-1, Math.min(1, body.readFloatLE(i * 4)));
    pcm.writeInt16LE(Math.round(v * 32767), i * 2);
  }
  fs.appendFileSync(pcmPath(id), pcm);
}
