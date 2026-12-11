"use client";

import { Fragment, useEffect, useState, useCallback, useMemo } from "react";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { StatCard } from "@/components/ui/stat-card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";

import {
  Users, RefreshCw, Search, ChevronUp, ChevronDown,
  ArrowUpDown, Download, UserX, Wallet, MapPin, UserCheck,
  MoreHorizontal, ShieldCheck, ShieldOff, ChevronRight, UserMinus, CirclePlus, Ban, Trash2,
} from "lucide-react";
import { AdminCreditDialog } from "@/components/billing/admin-credit";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import * as api from "@/lib/api";
import { useEventStream } from "@/hooks/useEventStream";
import { toast } from "sonner";
import { WindowDays, formatMoney } from "@/components/admin/investor-figures";

type Payload = Awaited<ReturnType<typeof api.fetchAdminUsers>>;
type User = Payload["users"][number];
type Bucket = { id: string; label: string; definition: string; customers: number; accounts: string[] };
type SortKey = "email" | "role" | "created_at" | "wallet_balance_cad" | "total_jobs";

const EMPTY_USERS: User[] = [];

const RANGES = [
  { label: "7d", days: 7 },
  { label: "30d", days: 30 },
  { label: "90d", days: 90 },
];

function readDrill() {
  if (typeof window === "undefined") return { place: "", segment: "", q: "", days: 30 };
  const params = new URLSearchParams(window.location.search);
  const parsed = Number(params.get("days") || "30");
  return {
    place: params.get("place") || "",
    segment: params.get("segment") || "",
    q: params.get("q") || "",
    days: parsed >= 1 && parsed <= 365 ? parsed : 30,
  };
}

function placeKey(user: User): string {
  return `${user.country_name || "Unknown"}|${user.region_name || "Unknown"}`;
}

function placeLabel(user: User): string {
  return `${user.country_name || "Unknown"}, ${user.region_name || "Unknown"}`;
}

function UserSortHeader({
  label, field, sortKey, sortDir, onSort,
}: {
  label: string;
  field: SortKey;
  sortKey: SortKey;
  sortDir: "asc" | "desc";
  onSort: (key: SortKey) => void;
}) {
  return (
    <th className="py-3 px-4 text-left font-medium cursor-pointer select-none hover:text-text-primary transition-colors" onClick={() => onSort(field)}>
      <span className="inline-flex items-center gap-1">
        {label}
        {sortKey === field ? (
          sortDir === "asc" ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />
        ) : (
          <ArrowUpDown className="h-3 w-3 opacity-30" />
        )}
      </span>
    </th>
  );
}

export default function AdminUsersPage() {
  const initial = readDrill();
  const [payload, setPayload] = useState<Payload | null>(null);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const [searchQuery, setSearchQuery] = useState(initial.q);
  const [place, setPlace] = useState(initial.place);
  const [segment, setSegment] = useState(initial.segment);
  const [days, setDays] = useState(initial.days);
  const [sortKey, setSortKey] = useState<SortKey>("created_at");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(0);
  const pageSize = 50;
  const [expandedUser, setExpandedUser] = useState<string | null>(null);
  const [actionMenu, setActionMenu] = useState<string | null>(null);
  const [teams, setTeams] = useState<api.AdminTeam[]>([]);
  const [removeFromTeam, setRemoveFromTeam] = useState<{ teamId: string; email: string; teamName: string } | null>(null);
  const [creditTarget, setCreditTarget] = useState<User | null>(null);
  const [accountAction, setAccountAction] = useState<{ user: User; kind: "suspend" | "unsuspend" | "delete" } | null>(null);

  const load = useCallback((opts?: { refresh?: boolean }) => {
    if (opts?.refresh) setLoading(true);
    api.fetchAdminUsers(days)
      .then((response) => { setPayload(response); setFailed(false); })
      .catch(() => { setFailed(true); toast.error("Failed to load users"); })
      .finally(() => setLoading(false));
  }, [days]);

  useEffect(() => {
    let active = true;
    api.fetchAdminUsers(days)
      .then((response) => { if (active) { setPayload(response); setFailed(false); } })
      .catch(() => { if (active) { setFailed(true); toast.error("Failed to load users"); } })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [days]);

  useEventStream({
    eventTypes: ["user_registered", "user_role_changed", "user_admin_toggled"],
    onEvent: () => load({ refresh: true }),
  });

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (place) params.set("place", place); else params.delete("place");
    if (segment) params.set("segment", segment); else params.delete("segment");
    if (searchQuery) params.set("q", searchQuery); else params.delete("q");
    if (days !== 30) params.set("days", String(days)); else params.delete("days");
    const next = params.toString();
    window.history.replaceState(null, "", next ? `${window.location.pathname}?${next}` : window.location.pathname);
  }, [place, segment, searchQuery, days]);

  const loadTeams = useCallback(() => {
    api.fetchAdminTeams()
      .then((response) => setTeams(response.teams || []))
      .catch(() => { /* teams stay empty when that read fails */ });
  }, []);

  useEffect(() => { loadTeams(); }, [loadTeams]);

  const teamsByUser = useMemo(() => {
    const map: Record<string, { team_id: string; name: string; role: string; owner_email: string }[]> = {};
    for (const team of teams) {
      for (const member of team.members) {
        if (!map[member.email]) map[member.email] = [];
        map[member.email].push({ team_id: team.team_id, name: team.name, role: member.role, owner_email: team.owner_email });
      }
    }
    return map;
  }, [teams]);

  const users = payload?.users ?? EMPTY_USERS;
  const buckets = useMemo(() => {
    const groups = [
      ...(payload?.segments?.role || []),
      ...(payload?.segments?.paying || []),
      ...(payload?.segments?.product || []),
    ];
    return new Map(groups.map((bucket) => [bucket.id, bucket]));
  }, [payload]);

  const handleRemoveFromTeam = async () => {
    if (!removeFromTeam) return;
    try {
      await api.adminRemoveTeamMember(removeFromTeam.teamId, removeFromTeam.email);
      toast.success(`${removeFromTeam.email} removed from ${removeFromTeam.teamName}`);
      loadTeams();
      load();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to remove member");
    }
    setRemoveFromTeam(null);
  };

  const handleToggleAdmin = async (email: string) => {
    try {
      const res = await api.adminToggleAdmin(email);
      toast.success(`${email} admin ${res.is_admin ? "granted" : "revoked"}`);
      load();
    } catch { toast.error("Failed to toggle admin"); }
    setActionMenu(null);
  };

  const handleAccountAction = async () => {
    if (!accountAction) return;
    const { user, kind } = accountAction;
    setAccountAction(null);
    try {
      if (kind === "suspend") {
        await api.adminSuspendUser(user.email);
        toast.success(`${user.email} suspended and signed out`);
      } else if (kind === "unsuspend") {
        await api.adminUnsuspendUser(user.email);
        toast.success(`${user.email} restored`);
      } else {
        await api.adminDeleteUser(user.email);
        toast.success(`Deleting ${user.email}`, { description: "Suspended now; their data is removed from every store." });
      }
      load();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Action failed");
    }
  };

  const handleSetRole = async (email: string, role: string) => {
    try {
      await api.adminSetUserRole(email, role);
      toast.success(`${email} role set to ${role}`);
      load();
    } catch { toast.error("Failed to set role"); }
    setActionMenu(null);
  };

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortDir((current) => (current === "asc" ? "desc" : "asc"));
    else { setSortKey(key); setSortDir("desc"); }
    setPage(0);
  };

  const filtered = useMemo(() => {
    const selected = segment ? buckets.get(segment) : undefined;
    const allowed = selected ? new Set(selected.accounts) : null;
    let list = users;
    if (place) list = list.filter((user) => placeKey(user) === place);
    if (allowed) list = list.filter((user) => allowed.has(user.email));
    if (searchQuery) {
      const query = searchQuery.toLowerCase();
      list = list.filter((user) =>
        user.email?.toLowerCase().includes(query)
        || user.role?.toLowerCase().includes(query)
        || placeLabel(user).toLowerCase().includes(query),
      );
    }
    list = [...list].sort((a, b) => {
      const left = a[sortKey];
      const right = b[sortKey];
      if (left == null && right == null) return 0;
      if (left == null) return 1;
      if (right == null) return -1;
      const av = typeof left === "string" ? left.toLowerCase() : left;
      const bv = typeof right === "string" ? right.toLowerCase() : right;
      if (av < bv) return sortDir === "asc" ? -1 : 1;
      if (av > bv) return sortDir === "asc" ? 1 : -1;
      return 0;
    });
    return list;
  }, [users, searchQuery, sortKey, sortDir, place, segment, buckets]);

  const paged = filtered.slice(page * pageSize, (page + 1) * pageSize);
  const totalPages = Math.ceil(filtered.length / pageSize);
  const realUsers = users.filter((user) => !user.is_test);
  const walletsKnown = realUsers.every((user) => user.wallet_balance_cad != null);
  const walletTotal = walletsKnown ? realUsers.reduce((sum, user) => sum + (user.wallet_balance_cad || 0), 0) : null;
  const activityKnown = realUsers.length === 0 || realUsers.every((user) => user.is_active != null);
  const activeCount = activityKnown ? realUsers.filter((user) => user.is_active).length : null;

  const exportCsv = () => {
    if (!filtered.length) { toast.error("No data to export"); return; }
    const keys = ["email", "role", "is_test", "test_kind", "wallet_balance_cad", "total_jobs", "country_name", "region_name", "created_at"] as const;
    const csv = [keys.join(","), ...filtered.map((user) => keys.map((key) => `"${user[key] ?? ""}"`).join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "xcelsior-users.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const choosePlace = (next: string) => {
    setPlace((current) => (current === next ? "" : next));
    setPage(0);
  };
  const chooseSegment = (next: string) => {
    setSegment((current) => (current === next ? "" : next));
    setPage(0);
  };

  const renderBuckets = (title: string, rows: Bucket[] | undefined) => (
    <div>
      <p className="mb-2 text-xs font-medium uppercase tracking-wide text-text-muted">{title}</p>
      <div className="flex flex-wrap gap-2">
        {(rows || []).map((bucket) => (
          <button
            key={bucket.id}
            type="button"
            data-segment={bucket.id}
            title={bucket.definition}
            onClick={() => chooseSegment(bucket.id)}
            className={`rounded-lg border px-3 py-2 text-left text-sm transition-colors ${
              segment === bucket.id ? "border-accent-cyan bg-accent-cyan/10" : "border-border hover:border-accent-cyan/60"
            }`}
          >
            <span className="font-medium">{bucket.label}</span>
            <span className="ml-2 font-mono">{bucket.customers}</span>
            <span className="mt-1 block text-[11px] text-text-muted">{bucket.definition}</span>
          </button>
        ))}
      </div>
    </div>
  );

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-2xl font-bold">Customers</h1>
          <p className="mt-1 max-w-2xl text-sm text-text-muted">
            Headlines count real customers. The directory still lists demo and synthetic accounts, marked as tests.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <WindowDays days={days} presets={RANGES} onChange={(next) => { setDays(next); setPage(0); }} />
          <span className="text-sm text-text-muted">{filtered.length} shown</span>
          <Button variant="outline" size="sm" onClick={exportCsv}><Download className="h-3.5 w-3.5" /> CSV</Button>
          <Button variant="outline" size="sm" onClick={() => load({ refresh: true })}><RefreshCw className="h-3.5 w-3.5" /> Refresh</Button>
        </div>
      </div>

      {loading ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
          {[...Array(4)].map((_, i) => <div key={i} className="h-28 rounded-xl bg-surface skeleton-pulse" />)}
        </div>
      ) : failed || !payload ? (
        <Card><CardContent className="py-10 text-center text-sm text-text-muted">Customers could not be read.</CardContent></Card>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div data-series="real-customers" data-status="ok">
              <StatCard label="Real customers" value={String(payload.headline.real_customers)} icon={Users} glow="cyan" />
            </div>
            <div data-series="test-accounts" data-status="ok">
              <StatCard label="Test accounts" value={String(payload.headline.test_accounts)} icon={UserX} />
              <p className="mt-1.5 px-1 text-xs text-text-muted">Excluded from headlines, geography, and segments.</p>
            </div>
            <div data-series="active-customers" data-status={activeCount == null ? "unavailable" : "ok"}>
              <StatCard label="Billed in 30 days" value={activeCount == null ? "Unavailable" : String(activeCount)} icon={UserCheck} glow="emerald" />
              <p className="mt-1.5 px-1 text-xs text-text-muted">Last charge within 30 days. A charge is the meter&apos;s completion, or a billing cycle&apos;s period start. Inserting the meter is not a charge. The window above changes segments, not this count.</p>
            </div>
            <div data-series="real-wallets" data-status={walletTotal == null ? "unavailable" : "ok"}>
              <StatCard label="Real-customer wallets" value={walletTotal == null ? "Unavailable" : formatMoney(walletTotal)} icon={Wallet} glow="gold" />
              <p className="mt-1.5 px-1 text-xs text-text-muted">Prepaid balance. Not revenue.</p>
            </div>
          </div>
          {payload.enrichment_failed ? (
            <p className="text-xs text-text-muted">Wallet, billed jobs, or last use could not be read. Blank cells are missing, not zero.</p>
          ) : null}

          <Card data-series="customer-geography" data-status={payload.geography?.status || "unavailable"}>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-sm"><MapPin className="h-4 w-4" /> Where customers are</CardTitle>
            </CardHeader>
            <CardContent>
              <p className="mb-3 text-xs text-text-muted">
                {payload.geography?.note || "Account country and region. This is not where their hosts ran."}
              </p>
              {payload.geography?.status === "unavailable" ? (
                <p className="text-sm text-text-muted">Unavailable</p>
              ) : (payload.geography?.places || []).length === 0 ? (
                <p className="text-sm text-text-muted">No real customers yet.</p>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {payload.geography.places?.map((row) => {
                    const key = `${row.country}|${row.region}`;
                    return (
                      <button
                        key={key}
                        type="button"
                        data-place={key}
                        onClick={() => choosePlace(key)}
                        className={`rounded-lg border px-3 py-2 text-left text-sm ${place === key ? "border-accent-cyan bg-accent-cyan/10" : "border-border hover:border-accent-cyan/60"}`}
                      >
                        <span className="font-medium">{row.label}</span>
                        <span className="ml-2 font-mono">{row.customers}</span>
                      </button>
                    );
                  })}
                </div>
              )}
            </CardContent>
          </Card>

          <Card data-series="segments" data-status={payload.segments?.status || "unavailable"}>
            <CardHeader><CardTitle className="text-sm">Segments</CardTitle></CardHeader>
            <CardContent className="space-y-4">
              {payload.segments?.status === "unavailable" ? (
                <p className="text-sm text-text-muted">{payload.segments.note || "Unavailable"}</p>
              ) : (
                <>
                  {renderBuckets("Role", payload.segments?.role)}
                  {renderBuckets("Paying in this window", payload.segments?.paying)}
                  {renderBuckets("Product in this window", payload.segments?.product)}
                  {payload.segments?.note ? <p className="text-xs text-text-muted">{payload.segments.note}</p> : null}
                </>
              )}
              {(place || segment) ? (
                <button type="button" className="text-xs text-accent-cyan" onClick={() => { setPlace(""); setSegment(""); setPage(0); }}>
                  Clear geography and segment filters
                </button>
              ) : null}
            </CardContent>
          </Card>

          <Card className="glow-card brand-top-accent">
                <CardHeader>
                  <div className="flex items-center justify-between gap-3 flex-wrap">
                    <CardTitle className="flex items-center gap-2"><Users className="h-4 w-4" /> Directory</CardTitle>
                    <div className="relative w-72">
                      <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-text-muted" />
                      <Input
                        autoComplete="off"
                        autoCapitalize="none"
                        autoCorrect="off"
                        spellCheck={false}
                        placeholder="Search email, role, or place"
                        value={searchQuery}
                        onChange={(event) => { setSearchQuery(event.target.value); setPage(0); }}
                        className="pl-9 h-8 text-sm"
                      />
                    </div>
                  </div>
                </CardHeader>
                <CardContent>
                  {users.length === 0 ? (
                    <div className="flex flex-col items-center py-12 text-center">
                      <UserX className="mb-3 h-8 w-8 text-text-muted" />
                      <p className="font-medium">No accounts yet</p>
                      <p className="mt-1 max-w-md text-sm text-text-muted">Accounts appear here when someone registers. Real-customer figures stay empty until then.</p>
                    </div>
                  ) : paged.length === 0 ? (
                    <p className="py-4 text-sm text-text-muted">No accounts match this filter.</p>
                  ) : (
                    <>
                      <div className="overflow-x-auto">
                        <table className="w-full text-sm">
                          <thead>
                            <tr className="border-b border-border text-text-secondary">
                              <th className="py-3 px-4 w-8" />
                              <UserSortHeader label="Email" field="email" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                              <UserSortHeader label="Role" field="role" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                              <th className="py-3 px-4 text-center font-medium">Access</th>
                              <th className="py-3 px-4 text-center font-medium">Billed in 30 days</th>
                              <UserSortHeader label="Wallet" field="wallet_balance_cad" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                              <UserSortHeader label="Billed jobs" field="total_jobs" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                              <th className="py-3 px-4 text-left font-medium">Place</th>
                              <UserSortHeader label="Created" field="created_at" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                              <th className="py-3 px-4 w-10" />
                            </tr>
                          </thead>
                          <tbody>
                            {paged.map((user) => (
                              <Fragment key={user.email}>
                                <tr
                                  className="border-b border-border/50 hover:bg-surface-hover cursor-pointer"
                                  onClick={() => setExpandedUser(expandedUser === user.email ? null : user.email)}
                                >
                                  <td className="py-3 px-4">
                                    <ChevronRight className={`h-3.5 w-3.5 text-text-muted transition-transform ${expandedUser === user.email ? "rotate-90" : ""}`} />
                                  </td>
                                  <td className="py-3 px-4 font-medium">
                                    {user.email}
                                    {user.is_test ? (
                                      <span className="ml-2 rounded-full bg-accent-gold/10 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-accent-gold">
                                        Test{user.test_kind ? ` · ${user.test_kind}` : ""}
                                      </span>
                                    ) : null}
                                    {user.is_suspended ? (
                                      <span className="ml-2 rounded-full bg-accent-red/10 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-accent-red">Suspended</span>
                                    ) : null}
                                  </td>
                                  <td className="py-3 px-4"><Badge variant="default">{user.role || "submitter"}</Badge></td>
                                  <td className="py-3 px-4 text-center">
                                    <Badge variant={user.is_admin ? "active" : "default"}>{user.is_admin ? "Admin" : "Standard"}</Badge>
                                  </td>
                                  <td className="py-3 px-4 text-center">
                                    {user.is_active == null ? (
                                      <span className="text-text-muted">—</span>
                                    ) : user.is_active ? (
                                      <span className="text-emerald">Yes</span>
                                    ) : (
                                      <span className="text-text-muted">No</span>
                                    )}
                                  </td>
                                  <td className="py-3 px-4 text-right font-mono">{formatMoney(user.wallet_balance_cad)}</td>
                                  <td className="py-3 px-4 text-center font-mono">{user.total_jobs == null ? "—" : user.total_jobs}</td>
                                  <td className="py-3 px-4 text-text-muted">{placeLabel(user)}</td>
                                  <td className="py-3 px-4 text-text-muted whitespace-nowrap">{user.created_at ? new Date(user.created_at).toLocaleDateString() : "—"}</td>
                                  <td className="py-3 px-4 relative">
                                    <button type="button" onClick={(event) => { event.stopPropagation(); setActionMenu(actionMenu === user.email ? null : user.email); }} className="p-1 rounded hover:bg-surface-hover">
                                      <MoreHorizontal className="h-4 w-4 text-text-muted" />
                                    </button>
                                    {actionMenu === user.email ? (
                                      <div className="absolute right-4 top-10 z-50 w-48 rounded-lg border border-border bg-card shadow-lg py-1 text-sm" onClick={(event) => event.stopPropagation()}>
                                        <button type="button" onClick={() => handleToggleAdmin(user.email)} className="flex w-full items-center gap-2 px-3 py-2 hover:bg-surface-hover">
                                          {user.is_admin ? <ShieldOff className="h-3.5 w-3.5" /> : <ShieldCheck className="h-3.5 w-3.5" />}
                                          {user.is_admin ? "Revoke Admin" : "Grant Admin"}
                                        </button>
                                        <button type="button" onClick={() => { setCreditTarget(user); setActionMenu(null); }} disabled={!user.customer_id} className="flex w-full items-center gap-2 px-3 py-2 hover:bg-surface-hover disabled:opacity-50">
                                          <CirclePlus className="h-3.5 w-3.5 text-accent-gold" /> Add credits
                                        </button>
                                        <button type="button" onClick={() => { setAccountAction({ user, kind: user.is_suspended ? "unsuspend" : "suspend" }); setActionMenu(null); }} className="flex w-full items-center gap-2 px-3 py-2 hover:bg-surface-hover">
                                          {user.is_suspended ? <UserCheck className="h-3.5 w-3.5 text-emerald" /> : <Ban className="h-3.5 w-3.5 text-accent-red" />}
                                          {user.is_suspended ? "Restore account" : "Suspend account"}
                                        </button>
                                        <button type="button" onClick={() => { setAccountAction({ user, kind: "delete" }); setActionMenu(null); }} disabled={!!user.is_admin} className="flex w-full items-center gap-2 px-3 py-2 text-accent-red hover:bg-surface-hover disabled:opacity-50">
                                          <Trash2 className="h-3.5 w-3.5" /> Delete account
                                        </button>
                                        <div className="border-t border-border my-1" />
                                        <p className="px-3 py-1 text-[10px] text-text-muted uppercase tracking-wide">Set Role</p>
                                        {["submitter", "provider"].map((role) => (
                                          <button key={role} type="button" onClick={() => handleSetRole(user.email, role)} className={`flex w-full items-center gap-2 px-3 py-1.5 capitalize hover:bg-surface-hover ${(user.role || "submitter") === role ? "font-medium text-accent-cyan" : ""}`}>
                                            {role}
                                          </button>
                                        ))}
                                      </div>
                                    ) : null}
                                  </td>
                                </tr>
                                {expandedUser === user.email ? (
                                  <tr className="bg-surface/50">
                                    <td colSpan={10} className="px-8 py-4">
                                      <div className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-4">
                                        <div>
                                          <p className="mb-1 text-[10px] uppercase tracking-wide text-text-muted">Wallet</p>
                                          <p className="font-mono font-medium">{formatMoney(user.wallet_balance_cad)}</p>
                                        </div>
                                        <div>
                                          <p className="mb-1 text-[10px] uppercase tracking-wide text-text-muted">Billed jobs</p>
                                          <p className="font-mono font-medium">{user.total_jobs == null ? "—" : user.total_jobs}</p>
                                        </div>
                                        <div>
                                          <p className="mb-1 text-[10px] uppercase tracking-wide text-text-muted">Place</p>
                                          <p>{placeLabel(user)}</p>
                                        </div>
                                        <div>
                                          <p className="mb-1 text-[10px] uppercase tracking-wide text-text-muted">Created</p>
                                          <p>{user.created_at ? new Date(user.created_at).toLocaleString() : "—"}</p>
                                        </div>
                                      </div>
                                      {teamsByUser[user.email]?.length ? (
                                        <div className="mt-4 border-t border-border/50 pt-3">
                                          <p className="mb-2 text-[10px] uppercase tracking-wide text-text-muted">Teams</p>
                                          <div className="flex flex-wrap gap-2">
                                            {teamsByUser[user.email].map((membership) => {
                                              const isOwner = membership.owner_email === user.email;
                                              return (
                                                <div key={membership.team_id} className="flex items-center gap-2 rounded-lg border border-border/60 px-3 py-1.5 text-sm">
                                                  <Users className="h-3.5 w-3.5 text-text-muted" />
                                                  <span>{membership.name}</span>
                                                  <Badge variant="default">{membership.role}</Badge>
                                                  {isOwner ? <span className="text-[10px] font-medium text-accent-gold">OWNER</span> : (
                                                    <button type="button" onClick={(event) => { event.stopPropagation(); setRemoveFromTeam({ teamId: membership.team_id, email: user.email, teamName: membership.name }); }} className="text-text-muted hover:text-accent-red" title={`Remove from ${membership.name}`}>
                                                      <UserMinus className="h-3.5 w-3.5" />
                                                    </button>
                                                  )}
                                                </div>
                                              );
                                            })}
                                          </div>
                                        </div>
                                      ) : null}
                                    </td>
                                  </tr>
                                ) : null}
                              </Fragment>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      {totalPages > 1 ? (
                        <div className="mt-4 flex items-center justify-between border-t border-border pt-4">
                          <span className="text-xs text-text-muted">Page {page + 1} of {totalPages}</span>
                          <div className="flex gap-2">
                            <Button variant="outline" size="sm" disabled={page === 0} onClick={() => setPage((current) => current - 1)}>Previous</Button>
                            <Button variant="outline" size="sm" disabled={page >= totalPages - 1} onClick={() => setPage((current) => current + 1)}>Next</Button>
                          </div>
                        </div>
                      ) : null}
                    </>
                  )}
                </CardContent>
          </Card>
        </>
      )}

      <AdminCreditDialog
        open={creditTarget !== null}
        customerId={creditTarget?.customer_id ?? ""}
        recipient={creditTarget?.email ?? ""}
        onClose={() => setCreditTarget(null)}
        onCredited={() => load()}
      />
      <ConfirmDialog
        open={accountAction !== null}
        title={accountAction?.kind === "delete" ? "Delete account" : accountAction?.kind === "unsuspend" ? "Restore account" : "Suspend account"}
        description={
          accountAction?.kind === "delete"
            ? `Permanently delete ${accountAction.user.email}? The account is suspended right away, then its data is deleted from every store. This can't be undone.`
            : accountAction?.kind === "unsuspend"
              ? `Restore ${accountAction.user.email}? They can sign in and use their account again.`
              : `Suspend ${accountAction?.user.email ?? ""}? They're signed out everywhere and can't sign in, launch or spend until restored. Nothing is deleted.`
        }
        confirmLabel={accountAction?.kind === "delete" ? "Delete account" : accountAction?.kind === "unsuspend" ? "Restore" : "Suspend"}
        cancelLabel="Cancel"
        variant={accountAction?.kind === "unsuspend" ? "default" : "danger"}
        onConfirm={() => void handleAccountAction()}
        onCancel={() => setAccountAction(null)}
      />
      <ConfirmDialog
        open={removeFromTeam !== null}
        title="Remove Team Member"
        description={`Remove ${removeFromTeam?.email ?? ""} from team "${removeFromTeam?.teamName ?? ""}"? They will lose access to shared team resources.`}
        confirmLabel="Remove"
        cancelLabel="Cancel"
        variant="danger"
        onConfirm={handleRemoveFromTeam}
        onCancel={() => setRemoveFromTeam(null)}
      />
    </div>
  );
}
