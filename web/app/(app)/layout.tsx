import Link from "next/link";
import { Suspense } from "react";
import { BottomNav, ServerStatus, SideNav, SideNavLinks } from "@/components/nav";

export default function AppLayout({ children }: LayoutProps<"/">) {
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-56 shrink-0 flex-col justify-between border-r border-line bg-muted/60 p-4 md:flex">
        <div>
          <Link href="/" className="mb-6 block px-3 text-sm font-semibold">
            Urdu Medical ASR
          </Link>
          <Suspense fallback={<SideNavLinks />}>
            <SideNav />
          </Suspense>
        </div>
        <ServerStatus />
      </aside>
      <div className="min-w-0 flex-1">
        <div className="flex items-center justify-between border-b border-line bg-surface px-4 py-3 md:hidden">
          <Link href="/" className="text-sm font-semibold">
            Urdu Medical ASR
          </Link>
          <ServerStatus />
        </div>
        <main className="mx-auto w-full max-w-6xl px-4 py-6 pb-24 md:px-8 md:py-8 md:pb-8">{children}</main>
      </div>
      <Suspense>
        <BottomNav />
      </Suspense>
    </div>
  );
}
