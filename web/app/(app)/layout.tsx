import Link from "next/link";
import { Suspense } from "react";
import { BottomNav, Logo, NewConsultationLink, ServerStatus, SideNav, SideNavLinks } from "@/components/nav";

export default function AppLayout({ children }: LayoutProps<"/">) {
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col justify-between border-r border-line bg-surface px-4 py-5 md:flex">
        <div>
          <Link href="/" className="mb-7 flex min-h-11 items-center gap-2.5 px-2" aria-label="MedQuill home">
            <Logo />
          </Link>
          <NewConsultationLink />
          <p className="mb-2 mt-6 px-3 text-[11px] font-semibold uppercase tracking-wider text-ink-3">Menu</p>
          <Suspense fallback={<SideNavLinks />}>
            <SideNav />
          </Suspense>
        </div>
        <ServerStatus />
      </aside>
      <div className="min-w-0 flex-1">
        <div className="sticky top-0 z-20 flex items-center justify-between border-b border-line bg-surface/85 px-4 py-3 backdrop-blur-md md:hidden">
          <Link href="/" className="flex min-h-11 items-center gap-2" aria-label="MedQuill home">
            <Logo small />
          </Link>
          <ServerStatus compact />
        </div>
        <main className="mx-auto w-full max-w-6xl px-4 py-6 pb-28 md:px-10 md:py-10 md:pb-10">{children}</main>
      </div>
      <Suspense>
        <BottomNav />
      </Suspense>
    </div>
  );
}
