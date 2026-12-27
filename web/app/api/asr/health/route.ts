import { asrHealth } from "@/lib/asr";
import { connection } from "next/server";

export async function GET() {
  await connection();
  return Response.json(await asrHealth());
}
