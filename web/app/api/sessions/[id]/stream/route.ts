import { AsrDown, asrFetch } from "@/lib/asr";
import { db, getSession, recordedSeconds } from "@/lib/db";

// Starts (or, after a reload or pause, restarts) live recognition for a consultation.
export async function POST(_request: Request, ctx: RouteContext<"/api/sessions/[id]/stream">) {
  const id = Number((await ctx.params).id);
  const session = getSession(id);
  if (!session) return Response.json({ error: "consultation not found" }, { status: 404 });
  if (session.status !== "recording") return Response.json({ error: "this consultation has ended" }, { status: 409 });
  try {
    const stream = await asrFetch("/stream/start", {
      method: "POST",
      body: JSON.stringify({ labels: session.labels === 1 }),
    });
    // Utterance times from the speech server start at 0 for every stream; the consultation's
    // audio file continues, so remember where this stream starts in it.
    const offset = recordedSeconds(id);
    const health = await asrFetch("/health");
    db.prepare("UPDATE sessions SET stream_offset_s = ?, model = ? WHERE id = ?").run(offset, health.model, id);
    return Response.json({ streamId: stream.id, labels: stream.labels, offset });
  } catch (e) {
    return Response.json({ error: (e as Error).message }, { status: e instanceof AsrDown ? 503 : 500 });
  }
}
