"use client";

import { useTransition } from "react";
import { deleteSession } from "@/app/actions";

export function DeleteButton({
  sessionId,
  label = "Delete session",
  question = "Delete this session, its audio and its prescription? This cannot be undone.",
  back = "/sessions",
  className = "inline-flex min-h-10 items-center text-sm font-medium text-rec hover:underline underline-offset-4",
}: {
  sessionId: number;
  label?: string;
  question?: string;
  back?: "/sessions" | "/";
  className?: string;
}) {
  const [pending, startTransition] = useTransition();
  return (
    <button
      type="button"
      disabled={pending}
      onClick={() => {
        if (confirm(question)) startTransition(() => deleteSession(sessionId, back));
      }}
      className={className}
    >
      {pending ? "Deleting…" : label}
    </button>
  );
}
