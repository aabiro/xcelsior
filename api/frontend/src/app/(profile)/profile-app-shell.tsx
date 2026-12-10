"use client";

import { DashboardShell } from "../(dashboard)/dashboard-shell";
import { DashboardProviders } from "../(dashboard)/dashboard-providers";

/** A profile inside the app: the dashboard's providers and shell, as a profile (DashboardShell variant="profile"). */
export default function ProfileAppShell({ children }: { children: React.ReactNode }) {
  return (
    <DashboardProviders>
      <DashboardShell variant="profile">{children}</DashboardShell>
    </DashboardProviders>
  );
}
