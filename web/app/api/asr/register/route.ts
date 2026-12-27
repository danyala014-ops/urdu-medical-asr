import { asrFetch } from "@/lib/asr";

// Body: the doctor reading the passage, raw float32 16 kHz mono. Saves the voiceprint (voices/doctor.npy).
export async function POST(request: Request) {
  try {
    const body = await request.arrayBuffer();
    return Response.json(await asrFetch("/register", { method: "POST", body }));
  } catch (e) {
    return Response.json({ error: (e as Error).message }, { status: 400 });
  }
}
