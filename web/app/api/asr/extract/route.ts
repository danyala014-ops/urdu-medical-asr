import { extract } from "@/lib/asr";

// Body: {"lines": [{"role", "text"}]} -> draft prescription (used for "Detected so far" while recording).
export async function POST(request: Request) {
  try {
    const { lines } = await request.json();
    return Response.json(await extract(lines ?? []));
  } catch (e) {
    return Response.json({ error: (e as Error).message }, { status: 503 });
  }
}
