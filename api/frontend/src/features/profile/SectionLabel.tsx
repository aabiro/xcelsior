"use client";

import type { ReactNode } from "react";

/** A section's number and name: `[ 01 ] —— ABOUT`. */
export default function SectionLabel({ code, id, children }: { code: string; id?: string; children: ReactNode }) {
  return (
    <h2 id={id} className="pf-sl pf-mono">
      <b>[ {code} ]</b>
      <i aria-hidden="true" />
      {children}
    </h2>
  );
}
