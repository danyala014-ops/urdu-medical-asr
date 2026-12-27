import type { NextRequest } from "next/server";
import { searchPatients } from "@/lib/db";

// Patient search for the picker: ?q= name, phone or patient ID. Empty q -> most recent patients.
export async function GET(request: NextRequest) {
  const q = request.nextUrl.searchParams.get("q") ?? "";
  return Response.json(searchPatients(q.slice(0, 100)));
}
