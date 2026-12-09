"use client";

import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { CheckCircle2, Circle, Handshake, RefreshCw, Search, Server } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { adminProfileApi, type AdminProfileAccount } from "@/lib/profile-api";

type Action = "partner" | "member" | "core" | "uncore";

const STAGES: { key: "listed_at" | "verified_at" | "core_at"; label: string }[] = [
  { key: "listed_at", label: "Listed" },
  { key: "verified_at", label: "Verified by jobs" },
  { key: "core_at", label: "Core capacity" },
];

function day(iso: string | null): string {
  return iso ? new Date(iso).toLocaleDateString(undefined, { dateStyle: "medium" }) : "";
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : "The request failed";
}

function AccountRow({
  account,
  busy,
  onAction,
}: {
  account: AdminProfileAccount;
  busy: boolean;
  onAction: (account: AdminProfileAccount, action: Action) => void;
}) {
  const partner = account.kind === "partner";
  return (
    <div
      className="flex flex-col gap-3 rounded-lg border border-border p-4 md:flex-row md:items-center md:justify-between"
      data-testid={`account-${account.user_id}`}
    >
      <div className="min-w-0 space-y-1">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <span className="font-medium text-text-primary">{account.name || account.email}</span>
          {account.handle && <span className="text-sm text-text-muted">@{account.handle}</span>}
          <span className="rounded-full border border-border px-2 py-0.5 text-xs text-text-secondary">
            {partner ? "Partner" : "Member"}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 text-xs text-text-muted">
          <span className="truncate">{account.email}</span>
          <span className="inline-flex items-center gap-1">
            <Server className="h-3 w-3" aria-hidden />
            {account.hosts} {account.hosts === 1 ? "host" : "hosts"}
          </span>
        </div>
        {partner && (
          <ol className="flex flex-wrap gap-x-4 gap-y-1 pt-1 text-xs">
            {STAGES.map(({ key, label }) => {
              const at = account[key];
              return (
                <li
                  key={key}
                  className={at ? "inline-flex items-center gap-1 text-emerald" : "inline-flex items-center gap-1 text-text-muted"}
                >
                  {at ? <CheckCircle2 className="h-3.5 w-3.5" aria-hidden /> : <Circle className="h-3.5 w-3.5" aria-hidden />}
                  {label}
                  {at && <span className="text-text-secondary">{day(at)}</span>}
                </li>
              );
            })}
          </ol>
        )}
      </div>
      <div className="flex flex-wrap gap-2">
        {!partner && (
          <Button size="sm" disabled={busy} onClick={() => onAction(account, "partner")}>
            Make partner
          </Button>
        )}
        {partner && !account.core_at && (
          <Button
            size="sm"
            disabled={busy || !account.verified_at}
            title={account.verified_at ? undefined : "A completed job on its hosts verifies a partner first"}
            onClick={() => onAction(account, "core")}
          >
            Place in core capacity
          </Button>
        )}
        {partner && account.core_at && (
          <Button size="sm" variant="outline" disabled={busy} onClick={() => onAction(account, "uncore")}>
            Take off core capacity
          </Button>
        )}
        {partner && (
          <Button size="sm" variant="outline" disabled={busy} onClick={() => onAction(account, "member")}>
            Make member
          </Button>
        )}
      </div>
    </div>
  );
}

export default function AdminPartnersPage() {
  const [partners, setPartners] = useState<AdminProfileAccount[] | null>(null);
  const [query, setQuery] = useState("");
  const [found, setFound] = useState<AdminProfileAccount[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [confirming, setConfirming] = useState<{ account: AdminProfileAccount; action: Action } | null>(null);

  const loadPartners = useCallback(async () => {
    try {
      setPartners((await adminProfileApi.find()).accounts);
    } catch (err) {
      setPartners([]);
      toast.error(errorText(err));
    }
  }, []);

  useEffect(() => {
    void loadPartners();
  }, [loadPartners]);

  async function search(e: React.FormEvent) {
    e.preventDefault();
    const q = query.trim();
    if (!q) return;
    try {
      setFound((await adminProfileApi.find(q)).accounts);
    } catch (err) {
      toast.error(errorText(err));
    }
  }

  async function run(account: AdminProfileAccount, action: Action) {
    setBusy(true);
    try {
      if (action === "partner" || action === "member") {
        await adminProfileApi.setKind(account.user_id, action);
      } else {
        await adminProfileApi.setCore(account.user_id, action === "core");
      }
      toast.success(
        {
          partner: "Made a partner",
          member: "Made a member",
          core: "Placed in core capacity",
          uncore: "Taken off core capacity",
        }[action],
      );
      const fresh = await adminProfileApi.find(account.user_id);
      setFound((prev) => prev?.map((a) => (a.user_id === account.user_id ? fresh.accounts[0] ?? a : a)) ?? prev);
      await loadPartners();
    } catch (err) {
      toast.error(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  function onAction(account: AdminProfileAccount, action: Action) {
    if (action === "member" || action === "uncore") {
      setConfirming({ account, action });
    } else {
      void run(account, action);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-semibold text-text-primary">
            <Handshake className="h-6 w-6" aria-hidden />
            Partners
          </h1>
          <p className="text-sm text-text-secondary">
            Make an account a partner, and place a verified partner in core capacity.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={() => void loadPartners()} aria-label="Refresh">
          <RefreshCw className="h-4 w-4" aria-hidden />
        </Button>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Find an account</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <form onSubmit={search} className="flex gap-2">
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Email, handle or account id"
              aria-label="Email, handle or account id"
            />
            <Button type="submit" disabled={!query.trim()}>
              <Search className="mr-1 h-4 w-4" aria-hidden />
              Find
            </Button>
          </form>
          {found && found.length === 0 && (
            <p className="text-sm text-text-muted">No account matches that.</p>
          )}
          {found?.map((a) => (
            <AccountRow key={a.user_id} account={a} busy={busy} onAction={onAction} />
          ))}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Partners{partners ? ` (${partners.length})` : ""}</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          {partners === null && <p className="text-sm text-text-muted">Loading…</p>}
          {partners?.length === 0 && <p className="text-sm text-text-muted">No partners yet.</p>}
          {partners?.map((a) => (
            <AccountRow key={a.user_id} account={a} busy={busy} onAction={onAction} />
          ))}
        </CardContent>
      </Card>

      <ConfirmDialog
        open={confirming !== null}
        title={confirming?.action === "member" ? "Make this partner a member?" : "Take this partner off core capacity?"}
        description={
          confirming?.action === "member"
            ? "It stops being a partner and leaves core capacity. Its listed date is kept if it becomes a partner again."
            : "Placing it again later starts a new core capacity date."
        }
        confirmLabel={confirming?.action === "member" ? "Make member" : "Take off"}
        variant="danger"
        onCancel={() => setConfirming(null)}
        onConfirm={() => {
          const c = confirming;
          setConfirming(null);
          if (c) void run(c.account, c.action);
        }}
      />
    </div>
  );
}
