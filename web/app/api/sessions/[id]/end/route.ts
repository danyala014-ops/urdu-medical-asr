import { extract, extractionToItems } from "@/lib/asr";
import { db, getSession, getUtterances, now, recordedSeconds, replaceRxItems, sessionVitals } from "@/lib/db";

// End consultation: store its length and a draft prescription from the transcript.
export async function POST(_request: Request, ctx: RouteContext<"/api/sessions/[id]/end">) {
  const id = Number((await ctx.params).id);
  const session = getSession(id);
  if (!session) return Response.json({ error: "consultation not found" }, { status: 404 });
  if (session.status === "recording") {
    db.prepare("UPDATE sessions SET status = 'draft', ended_at = ?, duration_s = ? WHERE id = ?").run(
      now(),
      recordedSeconds(id),
      id,
    );
  }
  let warning: string | undefined;
  try {
    const lines = getUtterances(id).map((u) => ({ role: u.role, text: u.text }));
    const x = await extract(lines, "full");
    replaceRxItems(id, extractionToItems(x));
    // Vitals heard in the consultation fill in only what the doctor has not typed yet.
    const merged = { ...(x.vitals ?? {}), ...sessionVitals(session) };
    db.prepare("UPDATE sessions SET vitals = ? WHERE id = ?").run(JSON.stringify(merged), id);
  } catch (e) {
    warning = (e as Error).message; // the doctor can still write the prescription by hand
  }
  return Response.json({ ok: true, warning });
}
