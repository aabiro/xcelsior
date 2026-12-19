"use client";

/**
 * "Report a problem": a support ticket about one machine. The server attaches
 * the machine's state and its last log lines, so the owner only has to say
 * what they saw.
 */
import { useEffect, useState } from "react";
import { Loader2, Send } from "lucide-react";
import { Dialog } from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input, Label, TextArea } from "@/components/ui/input";
import { useLocale } from "@/lib/locale";
import { createSupportTicket, type HostIssue, type SupportTicket } from "@/lib/host-panel";
import { ApiError } from "@/lib/api";

export function ReportProblemDialog({
  open,
  onClose,
  hostId,
  hostName,
  issue,
}: {
  open: boolean;
  onClose: () => void;
  hostId: string;
  hostName: string;
  issue?: HostIssue | null;
}) {
  const { t } = useLocale();
  const [subject, setSubject] = useState("");
  const [body, setBody] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const [sent, setSent] = useState<SupportTicket | null>(null);

  useEffect(() => {
    if (!open) return;
    setSubject(issue ? `${hostName}: ${issue.title}` : t("dash.hostpanel.report_subject_default", { name: hostName }));
    setBody("");
    setError("");
    setSent(null);
  }, [open, issue, hostName, t]);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!subject.trim() || !body.trim() || sending) return;
    setSending(true);
    setError("");
    try {
      const res = await createSupportTicket({
        category: "hosting",
        subject: subject.trim(),
        body: body.trim(),
        host_id: hostId,
        ...(issue ? { issue_code: issue.code } : {}),
      });
      setSent(res.ticket);
    } catch (err) {
      setError(
        err instanceof ApiError && err.status === 429
          ? t("dash.hostpanel.report_limit")
          : err instanceof Error
            ? err.message
            : t("dash.hostpanel.report_failed"),
      );
    } finally {
      setSending(false);
    }
  };

  return (
    <Dialog open={open} onClose={onClose} title={t("dash.hostpanel.report_title")} description={t("dash.hostpanel.report_desc")}>
      {sent ? (
        <div className="space-y-4">
          <p className="text-sm text-text-secondary" role="status">
            {t("dash.hostpanel.report_sent", { number: sent.number })}
          </p>
          <div className="flex justify-end">
            <Button onClick={onClose}>{t("dash.hostpanel.done")}</Button>
          </div>
        </div>
      ) : (
        <form onSubmit={submit} className="space-y-4">
          <div className="space-y-1.5">
            <Label htmlFor="report-subject">{t("dash.hostpanel.report_subject")}</Label>
            <Input id="report-subject" value={subject} maxLength={200} onChange={(e) => setSubject(e.target.value)} required />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="report-body">{t("dash.hostpanel.report_body")}</Label>
            <TextArea
              id="report-body"
              rows={5}
              maxLength={8000}
              value={body}
              placeholder={t("dash.hostpanel.report_body_placeholder")}
              onChange={(e) => setBody(e.target.value)}
              required
            />
            <p className="text-xs text-text-muted">{t("dash.hostpanel.report_attach")}</p>
          </div>
          {error ? (
            <p role="alert" className="text-sm text-accent-red">
              {error}
            </p>
          ) : null}
          <div className="flex justify-end gap-2">
            <Button type="button" variant="ghost" onClick={onClose}>
              {t("dash.hostpanel.cancel")}
            </Button>
            <Button type="submit" disabled={sending || !subject.trim() || !body.trim()}>
              {sending ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Send className="h-4 w-4" aria-hidden />}
              {t("dash.hostpanel.report_send")}
            </Button>
          </div>
        </form>
      )}
    </Dialog>
  );
}
