"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Suspense } from "react";

const LINKS = [
  { href: "/", label: "Fleet" },
  { href: "/alerts", label: "Alerts" },
  { href: "/planner", label: "Planner" },
  { href: "/analytics", label: "Analytics" },
  { href: "/monitoring", label: "Monitoring" },
  { href: "/maintenance", label: "Maintenance" },
];

function isActive(pathname: string | null, href: string) {
  if (pathname == null) return false;
  // A machine's page belongs to the fleet.
  if (href === "/") return pathname === "/" || pathname.startsWith("/machines");
  return pathname === href || pathname.startsWith(`${href}/`);
}

function Links({ pathname }: { pathname: string | null }) {
  return (
    <ul className="flex flex-wrap gap-1">
      {LINKS.map((l) => {
        const active = isActive(pathname, l.href);
        return (
          <li key={l.href}>
            <Link
              href={l.href}
              aria-current={active ? "page" : undefined}
              className={`rounded-md px-2.5 py-1.5 text-sm ${
                active
                  ? "bg-background font-medium text-foreground"
                  : "text-ink-secondary hover:text-foreground"
              }`}
            >
              {l.label}
            </Link>
          </li>
        );
      })}
    </ul>
  );
}

function ActiveLinks() {
  return <Links pathname={usePathname()} />;
}

/** One navigation bar for every page, instead of a "← Fleet" link on each. */
export function NavBar() {
  return (
    <nav
      aria-label="Main"
      className="sticky top-0 z-10 border-b border-border bg-surface/95 backdrop-blur"
    >
      <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-x-6 gap-y-2 px-6 py-2">
        <Link href="/" className="text-sm font-semibold text-foreground">
          PredictAI
        </Link>
        {/* The active link depends on the URL, so it renders in a Suspense
            boundary: the static fallback is the same bar without a highlight. */}
        <Suspense fallback={<Links pathname={null} />}>
          <ActiveLinks />
        </Suspense>
      </div>
    </nav>
  );
}
