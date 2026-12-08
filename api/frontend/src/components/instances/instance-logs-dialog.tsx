"use client";

/**
 * The Logs window: the instance's own log and what its web terminal showed,
 * each copyable and downloadable, still there after the console is gone.
 */
import { useState } from "react";
import { Copy, Download } from "lucide-react";
import { toast } from "sonner";
import { Dialog } from "@/components/ui/dialog";
import { LogViewer } from "@/components/ui/log-viewer";
import { readTranscript } from "@/lib/terminal-transcript";
import { useLocale } from "@/lib/locale";

interface InstanceLogsDialogProps {
  jobId: string;
  open: boolean;
  onClose: () => void;
  live: boolean;
}

export function InstanceLogsDialog({ jobId, open, onClose, live }: InstanceLogsDialogProps) {
  const { t } = useLocale();
  const [tab, setTab] = useState<"instance" | "terminal">("instance");
  // Read on each render of the tab: it is a small local read, and the session
  // may still be growing in another part of the page.
  const transcript = open && tab === "terminal" ? readTranscript(jobId) : "";

  const copy = async () => {
    await navigator.clipboard.writeText(transcript);
    toast.success(t("dash.instances.logs_window.copied"));
  };
  const download = () => {
    const url = URL.createObjectURL(new Blob([transcript], { type: "text/plain" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `${jobId}-terminal-session.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const tabClass = (active: boolean) =>
    `rounded-md px-3 py-1.5 text-xs font-medium ${active ? "bg-surface-hover text-text-primary" : "text-text-muted hover:text-text-primary"}`;

  return (
    <Dialog open={open} onClose={onClose} title={t("dash.instances.logs_window.title")} className="max-w-3xl">
      <div className="mb-3 flex gap-1" role="tablist">
        <button role="tab" aria-selected={tab === "instance"} className={tabClass(tab === "instance")} onClick={() => setTab("instance")}>
          {t("dash.instances.logs_window.tab_instance")}
        </button>
        <button role="tab" aria-selected={tab === "terminal"} className={tabClass(tab === "terminal")} onClick={() => setTab("terminal")}>
          {t("dash.instances.logs_window.tab_terminal")}
        </button>
      </div>
      {tab === "instance" ? (
        <LogViewer jobId={jobId} live={live} />
      ) : (
        <div data-testid="terminal-transcript">
          <div className="mb-2 flex items-center justify-between gap-2">
            <p className="text-xs text-text-muted">{t("dash.instances.logs_window.terminal_note")}</p>
            <div className="flex gap-2">
              <button className="inline-flex items-center gap-1 text-xs text-text-muted hover:text-text-primary disabled:opacity-40" onClick={copy} disabled={!transcript}>
                <Copy className="h-3.5 w-3.5" /> {t("dash.instances.logs_window.copy")}
              </button>
              <button className="inline-flex items-center gap-1 text-xs text-text-muted hover:text-text-primary disabled:opacity-40" onClick={download} disabled={!transcript}>
                <Download className="h-3.5 w-3.5" /> {t("dash.instances.logs_window.download")}
              </button>
            </div>
          </div>
          <pre className="max-h-[55vh] overflow-auto whitespace-pre-wrap rounded-md border border-border bg-background p-3 font-mono text-xs text-text-secondary">
            {transcript || t("dash.instances.logs_window.terminal_empty")}
          </pre>
        </div>
      )}
    </Dialog>
  );
}
