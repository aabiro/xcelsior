#!/usr/bin/env node
// Xcelsior CLI Wizard — Entry Point
// Structured setup wizard: auth → browse GPUs → pick → configure → pay → launch.
// Hexara performs on a stage beside the steps (wide terminals) or above them
// (tall ones); small terminals get his lines without the sprite.
// Press "?" at any step to ask Hexara for help inline.

import React, { useState, useCallback, useMemo, useEffect, useRef } from "react";
import { render, measureElement, Box, Text, useApp, useInput, type DOMElement } from "ink";
import { HexaraStage, STAGE_ROWS, roamFor } from "./HexaraStage.js";
import { computeWizardBranch, computeWizardMood } from "./hexara-choreography.js";
import { HexaraDirector } from "./useWizardAnimation.js";
import { spriteCapable } from "./capability.js";
import { useRepaintOnNarrow, useTerminalSize } from "./use-terminal-width.js";
import { STATE_COLORS } from "../sprites/wizard/wizard-sprite.js";
import { WIZARD_STEPS, STATIC_STEP_HELP, ASK_HEXARA_KEY } from "./wizard-flow.js";
import { useWizardFlow } from "./useWizardFlow.js";
import { StatusGate } from "./StatusGate.js";
import { WorkScreen } from "./WorkScreen.js";
import { buildTaskList, computeTaskStates } from "./task-model.js";
import { timeHintForStep, buildMarketplaceSlides, LEARN_SLIDES, sdkLearnSlides } from "./learn-content.js";
import { TitleBar, KeybindFooter } from "./chrome.js";
import { StartupCard } from "./StartupCard.js";
import { detectEnvironment } from "./environment.js";
import { isEntryModule } from "./entry-module.js";
import {
  ProgressBar,
  SelectStep,
  TextStep,
  AutoCheckStep,
  ConfirmStep,
  SdkSnippetStep,
  DoneStep,
  AiResponse,
  AiPrompt,
  DeviceAuthStep,
  ManualTokenStep,
  GpuBrowseStep,
  PaymentGateStep,
  ProviderSummaryStep,
  BrandSpinner,
} from "./steps.js";

// Long-running step types where the two-pane WorkScreen (Learn + Tasks) shows.
const WORK_STEP_TYPES = ["auto-check", "auto-fetch", "payment-gate"];

/** Width of the step column. */
const CONTENT_WIDTH = 64;
/** Hexara's stage when it stands beside the steps. */
const SIDE_STAGE_WIDTH = 54;
/** Gap between the step column and the stage. */
const STAGE_GAP = 3;

export type StageLayout = "side" | "top" | "compact";

/** Rows the top stage adds: its margin, the stage, and up to two caption lines. */
const TOP_STAGE_EXTRA_ROWS = 1 + STAGE_ROWS + 2;

/**
 * Where Hexara performs. Beside the steps when the terminal is wide enough,
 * above them when there is room, otherwise not at all — Ink redraws the whole
 * screen every frame once its output is taller than the terminal, so a stage
 * that does not fit would turn his animation into flicker.
 *
 * `needed` is the rows the screen takes without him, measured from the last
 * frame. Without it, "above" assumes the tallest step, which kept him off
 * every ordinary terminal even on the four-line opening question.
 */
export function chooseStageLayout(columns: number, rows: number, canDraw: boolean, needed?: number): StageLayout {
    if (!canDraw) return "compact";
    const fits = needed === undefined || needed + 2 < rows;
    if (fits && columns >= CONTENT_WIDTH + STAGE_GAP + SIDE_STAGE_WIDTH && rows >= STAGE_ROWS + 9) return "side";
    if (columns < CONTENT_WIDTH + 2) return "compact";
    if (needed === undefined) return rows >= STAGE_ROWS + 30 ? "top" : "compact";
    return needed + TOP_STAGE_EXTRA_ROWS < rows ? "top" : "compact";
}

export function App() {
  const { exit } = useApp();
  const [exiting, setExiting] = useState(false);

  const {
    step,
    stepIndex,
    answers,
    wizardState,
    wizardMessage,
    checkResults,
    aiResponse,
    aiStreaming,
    submitAnswer,
    askAi,
    dismissAi,
    isComplete,
    deviceAuth,
    switchToManualAuth,
    retryDeviceAuth,
    openBrowserNow,
    browserOpened,
    submitManualToken,
    gpuListings,
    gpuOptions,
    imageOptions,
    hostGpuSelectOptions,
    hostGpuAlsoSelectOptions,
    instanceInfo,
    validationError,
    confirmError,
    launchSummary,
    paymentGate,
    skipPayment,
    browseError,
    checkCanRetry,
    checkAwaitContinue,
    retryCheck,
    skipCheck,
    changePath,
    continueFromCheck,
    continueFromAuth,
    tokenSaveError,
    deviceAuthEnvPath,
    aiAvailable,
    showAiPrompt,
    toggleAiPrompt,
    chatHistory,
    currentAiQuestion,
    providerSummary,
    pendingConfirmation,
    confirmAi,
    aiToolCalls,
    transitioning,
    hasAiDetails,
    revealAi,
    resumeInfo,
    flushCheckpoint,
    gatePhase,
    serviceStatus,
    proceedFromGate,
    recheckGate,
    continueAnywayFromGate,
    resumedStepLabel,
    checkProgress,
    marketplaceStats,
  } = useWizardFlow();

  // Hexara: one director for the whole session, so his routine carries on when
  // the stage moves between layouts. It only animates where he can be drawn.
  const canDraw = useMemo(() => spriteCapable(), []);
  const [director] = useState(() => new HexaraDirector({ animate: canDraw }));
  const { columns, rows } = useTerminalSize();
  useRepaintOnNarrow();
  // Rows the screen takes without Hexara: everything but his slot, with the
  // step column standing in for the row it shares with the side stage.
  const rootRef = useRef<DOMElement>(null);
  const slotRef = useRef<DOMElement>(null);
  const rowRef = useRef<DOMElement>(null);
  const stepsRef = useRef<DOMElement>(null);
  const [needed, setNeeded] = useState<number | undefined>(undefined);
  useEffect(() => {
    if (!rootRef.current || !slotRef.current || !rowRef.current || !stepsRef.current) return;
    const height = measureElement(rootRef.current).height - measureElement(slotRef.current).height
      - measureElement(rowRef.current).height + measureElement(stepsRef.current).height;
    if (height !== needed) setNeeded(height);
  });
  const stageLayout = chooseStageLayout(columns, rows, canDraw, needed);
  const stageWidth = stageLayout === "side" ? SIDE_STAGE_WIDTH : CONTENT_WIDTH;
  useEffect(() => {
    director.start();
    return () => director.stop();
  }, [director]);
  useEffect(() => {
    director.setRoam(roamFor(stageWidth));
  }, [director, stageWidth]);

  // Prefer live marketplace charts in the Learn pane; fall back to concept cards.
  const learnSlides = useMemo(() => {
    if (answers.mode === "sdk") return sdkLearnSlides();
    if (!marketplaceStats) return undefined;
    const live = buildMarketplaceSlides(marketplaceStats);
    if (live.length === 0) return undefined;
    return [...live, ...LEARN_SLIDES.filter((s) => s.mode === "learn")];
  }, [answers.mode, marketplaceStats]);

  const gateOpen = gatePhase !== "passed" && !isComplete;
  const statusUrl = `${(answers["_api_base_url"] as string) || "https://xcelsior.ca"}/dashboard`;
  const env = useMemo(() => detectEnvironment(), []);
  // When Hexara is unavailable, surface static per-step help (Part A). Keyed by
  // step id, falling back to checkId (STATIC_STEP_HELP uses checkIds like "versions").
  const staticHelp = !aiAvailable
    ? (STATIC_STEP_HELP[step.id] ?? STATIC_STEP_HELP[step.checkId ?? ""])
    : undefined;

  // Live task checklist (Part D) — derived as a view over the real flow state.
  const tasks = useMemo(() => {
    const mode = answers.mode as string | undefined;
    const list = buildTaskList(mode);
    if (list.length === 0) return list;
    const completedStepIds = WIZARD_STEPS.slice(0, stepIndex).map((s) => s.id);
    return computeTaskStates(list, {
      currentStepId: step.id,
      completedStepIds,
      checkResults,
      currentFailed: checkCanRetry,
    });
  }, [answers.mode, stepIndex, step.id, checkResults, checkCanRetry]);

  // Rolling status log of granular sub-actions (Part E) — sourced from the
  // wizard's own message stream, deduped so repeats don't spam the strip.
  const [statusLog, setStatusLog] = useState<string[]>([]);
  useEffect(() => {
    if (!wizardMessage) return;
    setStatusLog((prev) => (prev[prev.length - 1] === wizardMessage ? prev : [...prev, wizardMessage].slice(-12)));
  }, [wizardMessage]);

  // Two-pane WorkScreen is shown only on long-running steps with latency to fill.
  const isWorkStep =
    !gateOpen &&
    !isComplete &&
    !!answers.mode &&
    WORK_STEP_TYPES.includes(step.type) &&
    aiResponse === null &&
    !showAiPrompt &&
    !transitioning;

  const handleExit = useCallback(() => {
    flushCheckpoint();
    setExiting(true);
  }, [flushCheckpoint]);
  const exitRef = useRef(exit);
  exitRef.current = exit;
  useEffect(() => {
    director.onDone = () => exitRef.current();
  }, [director]);
  useEffect(() => {
    // His farewell plays only where he is on screen; otherwise quit at once.
    if (exiting) director.setExiting(true, { immediate: stageLayout === "compact" });
  }, [director, exiting, stageLayout]);

  // Global "?" keybind — opens AI prompt on any step that supports it
  useInput((input, key) => {
    // Quit from anywhere — q exits (except text input & done step which handle q natively)
    if (input === "q" && step.type !== "text" && step.type !== "done" && !showAiPrompt) {
      handleExit();
      return;
    }
    // Ctrl+C also triggers exit animation
    if (key.ctrl && input === "c") {
      handleExit();
      return;
    }
    // AI confirmation handling
    if (pendingConfirmation) {
      if (input === "y" || input === "Y") confirmAi(true);
      if (input === "n" || input === "N") confirmAi(false);
      return;
    }
    if (input === ASK_HEXARA_KEY && aiAvailable && aiResponse === null && !showAiPrompt && !aiStreaming) {
      // Only on steps where text input isn't active (text steps handle ? natively)
      if (step.type !== "text" && step.type !== "device-auth" && step.type !== "done") {
        toggleAiPrompt();
      }
    }
    // Reveal buffered AI details
    if ((input === "d" || input === "D") && hasAiDetails && !aiStreaming) {
      revealAi();
      return;
    }
    // Device auth controls — only when still pending/error, not after authorized
    if (step.type === "device-auth" && deviceAuth.status !== "authorized") {
      if ((input === "m" || input === "M") && (deviceAuth.status === "waiting" || deviceAuth.status === "error")) switchToManualAuth();
      if (input === "\r" && deviceAuth.status === "error") retryDeviceAuth();
    }
    // Auto-fetch retry
    if (step.type === "auto-fetch" && browseError && input === "\r") {
      submitAnswer("retry");
    }
  });

  // Compute total steps based only on mode to prevent progress bar jumps
  const totalSteps = useMemo(() => {
    const mode = answers.mode as string | undefined;
    if (!mode) return WIZARD_STEPS.length;
    // Use a stable snapshot with only mode set for condition evaluation
    const stableAnswers: Record<string, string> = { mode };
    return WIZARD_STEPS.filter(
      (s) => !s.condition || s.condition(stableAnswers),
    ).length;
  }, [answers.mode]);
  const currentNum = WIZARD_STEPS.slice(0, stepIndex + 1).filter(
    (s) => !s.condition || s.condition(answers),
  ).length;

  const hexaraCtx = useMemo(() => ({
    exiting,
    isComplete,
    wizardState,
    step,
    mode: answers.mode as string | undefined,
    transitioning,
    aiStreaming,
    showAiPrompt,
    aiResponseOpen: aiResponse !== null,
    checkResults,
    browseError,
    deviceAuthStatus: deviceAuth.status,
    gateOpen,
    stepPulseKey: step.id,
  }), [
    exiting, isComplete, wizardState, step, answers.mode, transitioning,
    aiStreaming, showAiPrompt, aiResponse, checkResults, browseError,
    deviceAuth.status, gateOpen,
  ]);

  const wizardMood = useMemo(() => computeWizardMood(hexaraCtx), [hexaraCtx]);
  const wizardBranch = useMemo(() => computeWizardBranch(hexaraCtx), [hexaraCtx]);

  useEffect(() => {
    director.setMood(wizardMood);
  }, [director, wizardMood]);
  // A branch is a reaction to something happening, so it fires when the
  // reason changes — a new step, or a new line from Hexara — not every render.
  const lastBranchKey = useRef<string | null>(null);
  useEffect(() => {
    const key = wizardBranch ? `${wizardBranch}:${step.id}:${wizardMessage.slice(0, 24)}` : null;
    if (wizardBranch && key !== lastBranchKey.current) director.trigger(wizardBranch);
    lastBranchKey.current = key;
  }, [director, wizardBranch, step.id, wizardMessage]);

  const stage = stageLayout === "compact" ? null : (
    <HexaraStage
      director={director}
      width={stageWidth}
      caption={wizardMessage}
      captionColor={STATE_COLORS[wizardState]}
    />
  );

  return (
    <Box ref={rootRef} flexDirection="column" alignItems="center" width="100%">
      {/* Persistent branded title bar (Part I) */}
      <TitleBar />

      {/* Hexara above the steps, or — compact — just his line */}
      <Box ref={slotRef} flexDirection="column" alignItems="center">
        {stageLayout === "top" && <Box marginTop={1}>{stage}</Box>}
        {stageLayout === "compact" && (
          <Box justifyContent="center">
            <Text color={STATE_COLORS[wizardState]}>{wizardMessage}</Text>
          </Box>
        )}
      </Box>

      <Box ref={rowRef} flexDirection="row" alignItems="flex-start">
      <Box ref={stepsRef} flexDirection="column" alignItems="center">

      {/* Resume / expiry notices */}
      {resumeInfo.resumed && !isComplete && (
        <Box marginTop={1} width={64}>
          <Text color="#fbbf24">
            ↻ Resumed previous session{resumedStepLabel ? <Text> at: <Text bold>{resumedStepLabel}</Text></Text> : null}
          </Text>
        </Box>
      )}
      {resumeInfo.needsReauth && !isComplete && (
        <Box marginTop={1} width={64}>
          <Text color="#fbbf24">Sign in again to continue where you left off</Text>
        </Box>
      )}

      {/* Opening: startup card while checking; gate panel when degraded/blocked */}
      {gateOpen && (
        <Box marginTop={1}>
          {gatePhase === "checking" ? (
            <StartupCard env={env} />
          ) : (
            <StatusGate
              phase={gatePhase}
              report={serviceStatus}
              statusUrl={statusUrl}
              onProceed={proceedFromGate}
              onRecheck={recheckGate}
              onContinueAnyway={continueAnywayFromGate}
            />
          )}
        </Box>
      )}

      {!gateOpen && (<>
      {/* Progress bar — hidden until mode is chosen, and replaced by the task pane on work steps */}
      {!isComplete && answers.mode && !isWorkStep && <ProgressBar current={currentNum} total={totalSteps} />}

      {/* Two-pane Learn + Tasks layout on long-running steps (Part B) */}
      {isWorkStep && (
        <Box marginTop={1}>
          <WorkScreen
            maxWidth={stageLayout === "side" ? columns - SIDE_STAGE_WIDTH - STAGE_GAP - 2 : undefined}
            tasks={tasks}
            slides={learnSlides}
            log={statusLog}
            tail={checkProgress}
            intro={timeHintForStep(step.id)}
            nudge={aiAvailable ? `Press ${ASK_HEXARA_KEY} to ask Hexara anything while you wait` : null}
            aiAvailable={aiAvailable}
          />
        </Box>
      )}

      {/* AI escape hatch response */}
      {aiResponse !== null && (
        <Box marginTop={1} width={64}>
          <AiResponse
            response={aiResponse}
            streaming={aiStreaming}
            onDismiss={dismissAi}
            chatHistory={chatHistory}
            currentQuestion={currentAiQuestion ?? undefined}
            toolCalls={aiToolCalls}
            pendingConfirmation={pendingConfirmation ?? undefined}
          />
        </Box>
      )}

      {/* Inline AI prompt (for non-text steps) */}
      {showAiPrompt && aiResponse === null && (
        <Box marginTop={1} width={64}>
          <AiPrompt
            onSubmit={askAi}
            onCancel={toggleAiPrompt}
          />
        </Box>
      )}

      {/* Spinner during choreography transition */}
      {transitioning && (
        <Box marginTop={1}>
          <BrandSpinner />
        </Box>
      )}

      {/* Step content (hidden while AI response is showing or during transition) */}
      {aiResponse === null && !showAiPrompt && !transitioning && (
        <Box flexDirection="column" marginTop={1} width={64}>
          {step.type === "select" && step.options && (
            <SelectStep
              options={step.id === "gpu-pick" ? gpuOptions
                : step.id === "image-pick" ? imageOptions
                : step.id === "host-gpu" ? hostGpuSelectOptions
                : step.id === "host-gpu-also" ? hostGpuAlsoSelectOptions
                : step.options}
              onSelect={(v) => submitAnswer(v)}
            />
          )}

          {step.type === "text" && (
            <TextStep
              placeholder={step.placeholder}
              onSubmit={(v) => submitAnswer(v)}
              onAskAi={aiAvailable ? askAi : undefined}
              validationError={validationError}
            />
          )}

          {step.type === "auto-check" && (
            <AutoCheckStep
              results={checkResults[step.id]}
              canRetry={checkCanRetry}
              awaitContinue={checkAwaitContinue}
              required={step.checkRequired}
              staticHelp={staticHelp}
              staticHelpTitle={answers["api-key"] ? undefined : "Hexara can help once you're signed in. Until then, here's how to fix it:"}
              successTitle={{
                docker: "Docker environment ready!",
                api: "Connection verified!",
                gpu: "GPUs detected!",
                versions: "Version checks passed!",
                benchmark: "Benchmarks complete!",
                network: "Network tests passed!",
                verify: "Local hardware checks passed!",
                "host-register": "Host registered as pending verification!",
                admission: "Compatibility recorded; admission remains pending.",
                launch: "Instance launched!",
                wallet: "Wallet check passed!",
                "sdk-detect": "Project detected!",
                "sdk-install": "SDK package ready!",
                "sdk-credentials": "Credentials configured!",
                "sdk-verify": "API connection verified!",
              }[step.checkId ?? ""] ?? "All checks passed!"}
              onRetry={retryCheck}
              onSkip={skipCheck}
              onChangePath={changePath}
              onContinue={continueFromCheck}
            />
          )}

          {step.type === "confirm" && step.id === "provider-summary" && providerSummary && (
            <ProviderSummaryStep
              summary={providerSummary}
              onConfirm={(yes) => submitAnswer(yes ? "yes" : "no")}
              error={confirmError}
            />
          )}

          {step.type === "confirm" && step.id === "sdk-snippet" && (
            <SdkSnippetStep
              snippet={(answers["_sdk_snippet"] as string) || ""}
              envPath={(answers["_sdk_env_path"] as string) || ".env.local"}
              onConfirm={() => submitAnswer("yes")}
            />
          )}

          {step.type === "confirm" && step.id !== "sdk-snippet" && (step.id !== "provider-summary" || !providerSummary) && (
            <ConfirmStep
              label={step.confirmLabel ?? "Confirm?"}
              onConfirm={(yes) => submitAnswer(yes ? "yes" : "no")}
              summary={step.id === "confirm-launch" ? launchSummary : undefined}
              error={confirmError}
            />
          )}

          {step.type === "device-auth" && deviceAuth.status !== "manual" && (
            <DeviceAuthStep
              userCode={deviceAuth.userCode}
              verificationUri={deviceAuth.verificationUri}
              status={deviceAuth.status}
              token={deviceAuth.token ?? undefined}
              email={deviceAuth.email ?? undefined}
              errorMessage={deviceAuth.errorMessage ?? undefined}
              onContinue={continueFromAuth}
              onOpenBrowser={openBrowserNow}
              onBack={changePath}
              browserOpened={browserOpened}
              envPath={deviceAuthEnvPath}
              tokenSaveError={tokenSaveError}
              oauthClientId={answers["oauth-client-id"] as string | undefined}
              oauthClientSecret={answers["oauth-client-secret"] as string | undefined}
            />
          )}

          {step.type === "device-auth" && deviceAuth.status === "manual" && (
            <ManualTokenStep onSubmit={submitManualToken} />
          )}

          {step.type === "auto-fetch" && (
            <GpuBrowseStep
              loading={!browseError && gpuListings.length === 0}
              count={gpuListings.length}
              error={browseError ?? undefined}
            />
          )}

          {step.type === "payment-gate" && (
            <PaymentGateStep
              balance={paymentGate.balance}
              required={paymentGate.required}
              polling={paymentGate.polling}
              billingUrl={paymentGate.billingUrl}
              onSkip={skipPayment}
            />
          )}

          {step.type === "done" && (
            <DoneStep
              answers={answers}
              instanceInfo={instanceInfo ? {
                job_id: instanceInfo.job_id,
                host_ip: instanceInfo.host_ip,
                ssh_port: instanceInfo.ssh_port,
                status: instanceInfo.status,
              } : undefined}
              onExit={handleExit}
            />
          )}
        </Box>
      )}

      {/* Hint: AI escape hatch (visible after auth) */}
      {!isComplete && aiAvailable && step.type !== "device-auth" && aiResponse === null && !showAiPrompt && (
        <Box marginTop={1} width={64}>
          <Text dimColor>
            {step.type === "text"
              ? <>Type <Text bold>{ASK_HEXARA_KEY}</Text> followed by a question to ask Hexara for help</>
              : <>Press <Text bold>{ASK_HEXARA_KEY}</Text> to ask Hexara for help</>
            }
          </Text>
        </Box>
      )}

      {/* Persistent chat history from this step (visible even after dismiss) */}
      {chatHistory.length > 0 && aiResponse === null && !showAiPrompt && (
        <Box marginTop={1} width={64} flexDirection="column" borderStyle="single" borderColor="#374151" paddingX={1}>
          {chatHistory.map((msg, i) => (
            <Box key={i} flexDirection="column">
              <Text color="#00d4ff" dimColor>You: {msg.question}</Text>
              <Text wrap="wrap" dimColor>{msg.answer}</Text>
            </Box>
          ))}
        </Box>
      )}
      </>)}
      </Box>
      {stageLayout === "side" && <Box marginLeft={STAGE_GAP} marginTop={1}>{stage}</Box>}
      </Box>

      {/* Context-sensitive keybind footer (Part I) */}
      <Box marginTop={1}>
        <KeybindFooter
          ctx={{
            gatePhase,
            stepType: step.type,
            isComplete,
            aiAvailable,
            isWorkStep,
            canRetry: checkCanRetry,
            needsTopUp: checkResults[step.id]?.items.some((item) => !item.ok && item.topUp) ?? false,
            awaitContinue: checkAwaitContinue,
            showAiPrompt,
            aiResponseOpen: aiResponse !== null,
          }}
        />
      </Box>
    </Box>
  );
}

// Bootstrap only when run as the CLI entry — not when imported by tests.
if (isEntryModule(import.meta.url)) {
  render(<App />);
}
