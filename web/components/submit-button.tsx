"use client";

import { useFormStatus } from "react-dom";
import { btn } from "./ui";

/** Form submit button that shows it was pressed at once (and can't be pressed twice). */
export function SubmitButton({
  children,
  pendingText,
  disabled,
  variant = "primary",
  className = "",
}: {
  children: React.ReactNode;
  pendingText: string;
  disabled?: boolean;
  variant?: keyof typeof btn;
  className?: string;
}) {
  const { pending } = useFormStatus();
  return (
    <button type="submit" disabled={disabled || pending} aria-busy={pending} className={`${btn[variant]} ${className}`}>
      {pending && <Spinner />}
      {pending ? pendingText : children}
    </button>
  );
}

export function Spinner() {
  return <span className="h-4 w-4 animate-spin rounded-full border-2 border-current border-r-transparent" aria-hidden />;
}
