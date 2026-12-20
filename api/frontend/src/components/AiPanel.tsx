"use client";

import { useEffect, useRef, useState, FormEvent, useCallback } from "react";
import { Plus, Sparkles, X, ExternalLink, PanelRightClose } from "lucide-react";
import Link from "next/link";
import { AnimatePresence, motion } from "framer-motion";
import { useAiChat } from "@/hooks/useAiChat";
import { useLocale } from "@/lib/locale";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import {
  ToolCallBubble,
  ToolResultBubble,
  ConfirmationCard,
  MessageBubble,
  EmptyState,
  ChatInput,
  getStreamingState,
} from "@/components/ai/chat-messages";
import { XcelAiOnboarding, useAiOnboardingGate } from "@/components/ai/xcel-ai-onboarding";
import { AI_PREFILL_EVENT, takeAiPrefill, takeAiPrefillTopic } from "@/lib/ai-prefill";
import { AiHelpTopic } from "@/components/ai/ai-help-topic";

// ── AiPanel: Premium side panel ──────────────────────────────────────
export function AiPanel({ onClose }: { onClose: () => void }) {
  const { t } = useLocale();
  const {
    messages, isStreaming, error,
    suggestions,
    sendMessage, confirmAction, newConversation,
    loadSuggestions,
  } = useAiChat();

  const [input, setInput] = useState("");
  // The problem a host alert opened the panel for, and whether its question went.
  const [topic, setTopic] = useState<{ text: string; sent: boolean } | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const { showOnboarding, dismissOnboarding } = useAiOnboardingGate();

  useEffect(() => { loadSuggestions(); }, [loadSuggestions]);
  useEffect(() => { messagesEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);
  useEffect(() => { inputRef.current?.focus(); }, []);
  // A host alert opens the panel with its question typed in, not sent.
  useEffect(() => {
    const take = () => {
      const about = takeAiPrefillTopic();
      const prompt = takeAiPrefill();
      if (!prompt) return;
      setInput(prompt);
      setTopic(about ? { text: about, sent: false } : null);
      inputRef.current?.focus();
    };
    take();
    window.addEventListener(AI_PREFILL_EVENT, take);
    return () => window.removeEventListener(AI_PREFILL_EVENT, take);
  }, []);

  const handleSubmit = useCallback(() => {
    if (!input.trim() || isStreaming) return;
    const msg = input;
    setInput("");
    setTopic((current) => (current ? { ...current, sent: true } : current));
    sendMessage(msg);
  }, [input, isStreaming, sendMessage]);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSubmit();
      }
    },
    [handleSubmit],
  );

  const isEmpty = messages.length === 0;
  const { streamingMsgId, executingToolIds } = getStreamingState(messages, isStreaming);

  return (
    <div className="flex flex-col h-full bg-background/95 backdrop-blur-md ai-panel-border relative">
      <XcelAiOnboarding
        open={showOnboarding}
        onClose={dismissOnboarding}
        onComplete={() => inputRef.current?.focus()}
      />
      {/* Header, glass style */}
      <div className="flex items-center justify-between border-b border-border/30 px-3 py-3 bg-surface/30 backdrop-blur-sm">
        <div className="flex items-center gap-2">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-accent-cyan/20 to-accent-violet/10">
            <Sparkles className="h-6 w-6 text-accent-cyan" />
          </div>
          <span className="text-base font-semibold">{t("ai.title")}</span>
          <span className="rounded-full bg-accent-cyan/8 px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-widest text-accent-cyan/70">Beta</span>
        </div>
        <div className="flex items-center gap-0.5">
          <button
            onClick={() => {
              setTopic(null);
              newConversation();
            }}
            className="rounded-md p-2 text-text-muted hover:bg-surface-hover hover:text-text-primary transition-colors"
            title={t("ai.new_chat")}
          >
            <Plus className="h-6 w-6" />
          </button>
          <Link
            href="/dashboard/ai"
            onClick={onClose}
            className="rounded-md p-2 text-text-muted hover:bg-surface-hover hover:text-text-primary transition-colors"
            title={t("ai.open_full")}
          >
            <ExternalLink className="h-6 w-6" />
          </Link>
          <button
            onClick={onClose}
            className="rounded-md p-2 text-text-muted hover:bg-red-500/10 hover:text-red-400 transition-colors"
            title={t("ai.close_panel")}
          >
            <PanelRightClose className="h-6 w-6" />
          </button>
        </div>
      </div>

      <AiHelpTopic
        topic={topic?.text ?? null}
        sent={Boolean(topic?.sent)}
        onDismiss={() => setTopic(null)}
        className="mx-3 mt-3"
      />

      {/* Messages */}
      <div className="flex-1 overflow-y-auto px-3 py-3">
        {isEmpty ? (
          <EmptyState
            title={t("ai.welcome_title")}
            description={t("ai.panel_description")}
            suggestions={suggestions}
            onSuggestion={sendMessage}
            compact
          />
        ) : (
          <>
            <AnimatePresence initial={false}>
              {messages.map((msg) => (
                <motion.div
                  key={msg.id}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.15, ease: "easeOut" }}
                >
                  {msg.role === "tool_call" ? (
                    <ToolCallBubble msg={msg} isExecuting={executingToolIds.has(msg.id)} compact />
                  ) : msg.role === "tool_result" ? (
                    <ToolResultBubble msg={msg} compact />
                  ) : msg.role === "confirmation" ? (
                    <ConfirmationCard msg={msg} onConfirm={confirmAction} compact />
                  ) : (
                    <MessageBubble msg={msg} isLastStreaming={msg.id === streamingMsgId} compact />
                  )}
                </motion.div>
              ))}
            </AnimatePresence>
            <div ref={messagesEndRef} />
          </>
        )}
      </div>

      {/* Error */}
      {error && (
        <motion.div
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          className="mx-3 mb-2 rounded-lg bg-red-500/8 border border-red-500/15 px-2.5 py-1.5 text-[11px] text-red-400"
        >
          {error}
        </motion.div>
      )}

      {/* Input */}
      <ChatInput
        value={input}
        onChange={setInput}
        onSubmit={handleSubmit}
        onKeyDown={handleKeyDown}
        isStreaming={isStreaming}
        placeholder={t("ai.placeholder")}
        disclaimer={t("ai.disclaimer")}
        inputRef={inputRef}
        compact
      />
    </div>
  );
}
