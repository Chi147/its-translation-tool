import { useEffect, useRef, useState } from "react";
import "./App.css";
import logoBlue from "./logo-blue.png";
import { DATA_URL, TRANSLATION_URL, CONTROLLER_URL } from "./constants/urls";

type Theme = "dark" | "light";
type ViewMode = "single" | "split";
type LanguageMode = "fi-en" | "en-fi";
type Engine = "gpt" | "qwen" | "helsinki";

const DEFAULT_ENGINE: Engine = "gpt";
const DEFAULT_LANGUAGE_MODE: LanguageMode = "fi-en";

type TranslationMessage = {
  type?: string;
  text?: string;
  translation?: string;
  en?: string;
  english?: string;
  source_language?: string;
  target_language?: string;
  direction?: string;
  clear?: boolean;
  source_text?: string;
  source?: string;
  fi?: string;
  finnish?: string;
  transcript?: string;
  transcription?: string;
  partial?: string;
  final?: string;
};

const TRANSLATION_HEARTBEAT_MS = 2000;
const TRANSLATION_HEARTBEAT_TIMEOUT_MS = 6000;
const TRANSLATION_RECONNECT_MS = 750;
const DATA_RECONNECT_MS = 750;

function normalizeLanguage(value = "") {
  const v = value.toLowerCase();
  if (v.startsWith("fi")) return "fi";
  if (v.startsWith("en")) return "en";
  return v;
}

function languageName(code = "") {
  const c = normalizeLanguage(code);
  if (c === "fi") return "Finnish";
  if (c === "en") return "English";
  return code ? code.toUpperCase() : "Language";
}

function formatTime(seconds: number) {
  const mm = String(Math.floor(seconds / 60)).padStart(2, "0");
  const ss = String(seconds % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

function normalizeSpaces(text = "") {
  return text.replace(/\s+/g, " ").trim();
}

// SOURCE/legacy only — never use for translation output.
function getUncommittedSuffix(committed = "", live = "") {
  const base = normalizeSpaces(committed);
  const preview = normalizeSpaces(live);

  if (!preview) return "";
  if (!base) return preview;

  const normalizeToken = (token: string) =>
    token
      .toLocaleLowerCase()
      .replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");

  const baseWords = base.split(/\s+/).filter(Boolean);
  const previewWords = preview.split(/\s+/).filter(Boolean);

  const baseNorm = baseWords.map(normalizeToken);
  const previewNorm = previewWords.map(normalizeToken);

  if (previewNorm.length <= baseNorm.length) {
    const tail = baseNorm.slice(-previewNorm.length);
    if (tail.every((word, i) => word === previewNorm[i])) {
      return "";
    }
  }

  const commonFromStart = Math.min(baseNorm.length, previewNorm.length);
  let startMatch = 0;
  while (
    startMatch < commonFromStart &&
    baseNorm[startMatch] === previewNorm[startMatch]
  ) {
    startMatch++;
  }

  if (startMatch === baseNorm.length && previewNorm.length > baseNorm.length) {
    return previewWords.slice(startMatch).join(" ");
  }

  const maxOverlap = Math.min(baseNorm.length, previewNorm.length);

  for (let size = maxOverlap; size >= 1; size--) {
    let matches = true;
    for (let i = 0; i < size; i++) {
      if (baseNorm[baseNorm.length - size + i] !== previewNorm[i]) {
        matches = false;
        break;
      }
    }

    if (matches) {
      return previewWords.slice(size).join(" ");
    }
  }

  return preview;
}

// SOURCE/ASR only — 8899 translation is backend-owned.
function mergeSourceText(previous = "", incoming = "") {
  const oldText = normalizeSpaces(previous);
  const newText = normalizeSpaces(incoming);

  if (!newText) return oldText;
  if (!oldText) return newText;
  if (oldText === newText || oldText.endsWith(newText)) return oldText;

  if (newText.startsWith(oldText)) return newText;

  const max = Math.min(oldText.length, newText.length);
  for (let size = max; size >= 1; size--) {
    if (oldText.slice(-size) === newText.slice(0, size)) {
      return normalizeSpaces(oldText + " " + newText.slice(size));
    }
  }

  return normalizeSpaces(`${oldText} ${newText}`);
}

const REVEAL_STEP_MS = 250;
const SENTENCE_PAUSE_MS = 320;

const DEFAULT_SUBTITLE_FONT_SIZE = 34;
const MIN_SUBTITLE_FONT_SIZE = 22;
const MAX_SUBTITLE_FONT_SIZE = 50;
const SUBTITLE_FONT_SIZE_STEP = 2;

type RevealItem = {
  text: string;
  delayAfter: number;
  sentenceEnd: boolean;
  utteranceId: number;
};

function buildSentenceRevealQueue(
  text = "",
  utteranceId = 0,
): RevealItem[] {
  if (!text) return [];

  // Preserve backend characters exactly.
  //
  // Each item is one non-whitespace unit WITH its original leading
  // whitespace, e.g.:
  //
  //   " actually"
  //   " useful,"
  //   " citizens'"
  //   " Next"
  //
  // Concatenating these items recreates the backend string byte-for-byte
  // (for ordinary Unicode JS strings) without punctuation repair.
  const fragments = text.match(/\s*\S+/g) || [];
  const items: RevealItem[] = [];

  for (const fragment of fragments) {
    const trimmedEnd = fragment.trimEnd();

    const sentenceEnd =
      /[.!?]+["”’')\]]*$/.test(trimmedEnd);

    items.push({
      text: fragment,
      sentenceEnd,
      delayAfter: sentenceEnd
        ? SENTENCE_PAUSE_MS
        : REVEAL_STEP_MS,
      utteranceId,
    });
  }

  return items;
}


function AnimatedSubtitleText({
  text,
  placeholder,
  fontSize,
  isTarget = false,
  showPlaceholder = true,
}: {
  text: string;
  placeholder: string;
  fontSize: number;
  isTarget?: boolean;
  showPlaceholder?: boolean;
}) {
  const hasText = Boolean(text && text.trim());

  return (
    <div
      className={`subtitle-flow-text${isTarget ? " subtitle-flow-target" : ""}`}
      style={{
        fontSize: `${fontSize}px`,
        whiteSpace: "pre-wrap",
      }}
    >
      {hasText ? text : showPlaceholder ? placeholder : ""}
    </div>
  );
}


export default function App() {
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem("translation-theme") as Theme) || "dark");
  const [subtitleFontSize, setSubtitleFontSize] = useState(() => {
    const stored = Number(localStorage.getItem("translation-font-size"));

    if (
      Number.isFinite(stored) &&
      stored >= MIN_SUBTITLE_FONT_SIZE &&
      stored <= MAX_SUBTITLE_FONT_SIZE
    ) {
      return stored;
    }

    return DEFAULT_SUBTITLE_FONT_SIZE;
  });
  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [languageMode, setLanguageMode] = useState<LanguageMode>(DEFAULT_LANGUAGE_MODE);
  const [engine, setEngine] = useState<Engine>(DEFAULT_ENGINE);

  const [isRecording, setIsRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [sttConnected, setSttConnected] = useState(false);
  const [translatorConnected, setTranslatorConnected] = useState(false);
  const [microphoneConnected, setMicrophoneConnected] = useState(false);
  const [audioSignalSeen, setAudioSignalSeen] = useState(false);
  const [asrSeen, setAsrSeen] = useState(false);

  const [realtimeText, setRealtimeText] = useState("");
  const [transcript, setTranscript] = useState("");
  const [translation, setTranslation] = useState("");
  const [liveSubtitle, setLiveSubtitle] = useState("");
  const [sourceLanguage, setSourceLanguage] = useState("");
  const [targetLanguage, setTargetLanguage] = useState("");

  // Full finalized transcript history (used for Copy).
  const [finnishText, setFinnishText] = useState("");
  const [englishText, setEnglishText] = useState("");

  // Source transcript paired with the translation page currently on screen.
  const [sourcePageText, setSourcePageText] = useState("");

  const [controllerStatus, setControllerStatus] = useState("Checking controller...");
  const [backendState, setBackendState] = useState<"stopped" | "starting" | "ready" | "degraded" | "error">("stopped");
  const [isSwitchingMode, setIsSwitchingMode] = useState(false);
  const [isSwitchingEngine, setIsSwitchingEngine] = useState(false);

  const dataSocketRef = useRef<WebSocket | null>(null);
  const translationSocketRef = useRef<WebSocket | null>(null);

  // 8888 audio & whisper port reconnect 
  const dataReconnectTimerRef = useRef<number | null>(null);
  const keepDataSocketAliveRef = useRef(false);
  
  // 8899 translation port reconnect + hearbeat
  const translationHeartbeatTimerRef = useRef<number | null>(null);
  const translationReconnectTimerRef = useRef<number | null>(null);

  const lastTranslationPongRef = useRef<number>(0);

  // True means the app should keep 8899 alive.
  // False means the user intentionally stopped it.
  const keepTranslationSocketAliveRef = useRef(false);
  const audioContextRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const mediaProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const contentPanelRef = useRef<HTMLDivElement | null>(null);

  const transcriptRef = useRef("");
  const translationRef = useRef("");
  const backendVisibleTranslationRef = useRef("");
  const finnishTextRef = useRef("");
  const englishTextRef = useRef("");
  const revealQueueRef = useRef<RevealItem[]>([]);
  const revealTimerRef = useRef<number | null>(null);
  const revealRunningRef = useRef(false);
  const completedPageWaitingRef = useRef(false);
  const pageTextRef = useRef("");

  // Exact reveal items currently visible on the page. This lets font-size
  // changes reflow the current page instead of only affecting future words.
  const currentPageItemsRef = useRef<RevealItem[]>([]);
  const revealNextRef = useRef<(() => void) | null>(null);

  // Every backend utterance gets an id while its subtitle chunks arrive.
  // The following bilingual packet supplies the matching original transcript.
  const backendUtteranceIdRef = useRef(1);
  const sourceByUtteranceRef = useRef<Map<number, string>>(new Map());
  const activePageUtteranceIdRef = useRef<number | null>(null);

  const lastAudioSignalCheckRef = useRef(0);

  // TEMPORARY TEST HELPER FOR 8888 AUTO-RECONNECT.
  // Remove this useEffect after the 8888 reconnect test passes.
  useEffect(() => {
    (window as any).killAudioSocket = () => {
      const socket = dataSocketRef.current;

      console.log("[TEST] audio socket:", socket);

      if (!socket) {
        console.warn("[TEST] No audio socket exists");
        return;
      }

      console.log(
        "[TEST] 8888 readyState:",
        socket.readyState,
        "OPEN =",
        WebSocket.OPEN
      );

      if (socket.readyState !== WebSocket.OPEN) {
        console.warn(
          "[TEST] 8888 socket is not OPEN, current state:",
          socket.readyState
        );
        return;
      }

      console.log("[TEST] Manually closing OPEN 8888 audio socket");
      socket.close();
    };

    return () => {
      delete (window as any).killAudioSocket;
    };
  }, []);

  function addToLanguageColumn(language: string, text: string) {
    const clean = normalizeSpaces(text);
    if (!clean) return;

    if (language === "fi") {
      finnishTextRef.current = mergeSourceText(finnishTextRef.current, clean);
      setFinnishText(finnishTextRef.current);
    } else if (language === "en") {
      englishTextRef.current = mergeSourceText(englishTextRef.current, clean);
      setEnglishText(englishTextRef.current);
    }
  }

  function showSourceForUtterance(utteranceId: number | null) {
    activePageUtteranceIdRef.current = utteranceId;

    if (utteranceId === null) {
      setSourcePageText("");
      return;
    }

    setSourcePageText(
      sourceByUtteranceRef.current.get(utteranceId) || ""
    );
  }

  function clearDisplayedTranslationPage() {
    pageTextRef.current = "";
    currentPageItemsRef.current = [];
    setTranslation("");
    showSourceForUtterance(null);
  }

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("translation-theme", theme);
  }, [theme]);

  useEffect(() => {
    // On every fresh app load, make GPT + FI → EN the actual backend default.
    // This runs only once; after startup the user can freely switch engines
    // or language direction without being forced back to the defaults.
    void initializeDefaultConfiguration();

    const timer = window.setInterval(fetchControllerStatus, 700);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!isRecording) return;
    const timer = window.setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => window.clearInterval(timer);
  }, [isRecording]);

  useEffect(() => {
    localStorage.setItem(
      "translation-font-size",
      String(subtitleFontSize)
    );
  }, [subtitleFontSize]);

  async function initializeDefaultConfiguration() {
    try {
      setBackendState("starting");
      setControllerStatus("Loading default: GPT · FI → EN…");

      // Read the controller's real state first so we avoid unnecessary restarts.
      let response = await fetch(`${CONTROLLER_URL}/status`);

      if (!response.ok) {
        throw new Error(`Controller status HTTP ${response.status}`);
      }

      let status = await response.json();

      // Make GPT the real running engine, not just the highlighted UI button.
      if (
        status.engine !== DEFAULT_ENGINE ||
        status.state !== "ready"
      ) {
        setControllerStatus("Starting default engine: GPT…");

        response = await fetch(`${CONTROLLER_URL}/switch-engine`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ engine: DEFAULT_ENGINE }),
        });

        const engineData = await response.json();

        if (!response.ok || engineData.error) {
          throw new Error(
            engineData.error || `Engine switch HTTP ${response.status}`
          );
        }

        setEngine(DEFAULT_ENGINE);

        // The controller normally returns "starting" while the backend restarts.
        // Waiting here also guarantees the ports are healthy before mode setup.
        await waitForBackendReady();
      } else {
        setEngine(DEFAULT_ENGINE);
      }

      // Re-read status after the engine is ready because the engine restart may
      // have changed/reloaded the active language mode.
      response = await fetch(`${CONTROLLER_URL}/status`);

      if (!response.ok) {
        throw new Error(`Controller status HTTP ${response.status}`);
      }

      status = await response.json();

      // FI → EN is the application's default direction.
      if (status.mode !== DEFAULT_LANGUAGE_MODE) {
        setControllerStatus("Setting default language: FI → EN…");

        response = await fetch(`${CONTROLLER_URL}/switch-mode`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: DEFAULT_LANGUAGE_MODE }),
        });

        const modeData = await response.json();

        if (!response.ok || modeData.error) {
          throw new Error(
            modeData.error || `Language switch HTTP ${response.status}`
          );
        }

        setLanguageMode(DEFAULT_LANGUAGE_MODE);

        if (modeData.state === "starting") {
          await waitForBackendReady();
        }
      } else {
        setLanguageMode(DEFAULT_LANGUAGE_MODE);
      }

      // Pull the final live state/label/ports into the UI.
      await fetchControllerStatus();
    } catch (error) {
      console.error("[default startup]", error);

      setBackendState("error");
      setControllerStatus(
        `Default startup failed: ${
          error instanceof Error ? error.message : String(error)
        }`
      );
    }
  }

  async function fetchControllerStatus() {
    try {
      const response = await fetch(`${CONTROLLER_URL}/status`);
      const data = await response.json();

      if (
        data.engine === "gpt" ||
        data.engine === "qwen" ||
        data.engine === "helsinki"
      ) {
        setEngine(data.engine);
      }

      if (data.mode === "fi-en" || data.mode === "en-fi") {
        setLanguageMode(data.mode);
      }

      const nextState =
        data.state === "starting" || data.state === "ready" || data.state === "degraded" || data.state === "error"
          ? data.state
          : "stopped";
      setBackendState(nextState);

      if (nextState === "starting") {
        setControllerStatus(
          `Starting ${data.engine_label || data.engine || "engine"}…`
        );
      } else if (nextState === "ready") {
        setControllerStatus(
          `Ready: ${data.label || data.engine_label || data.mode || "controller"}`
        );
      } else if (nextState === "degraded") {
        const failedPorts = Object.entries(data.ports || {})
          .filter(([, open]) => !open)
          .map(([port]) => port)
          .join(", ");
      
        setControllerStatus(
          `Backend connection problem${failedPorts ? `: port ${failedPorts}` : ""}`
        );
      } else if (nextState === "error") {
        setControllerStatus(
          `Error: ${data.last_error || "backend failed"}`
        );
      } else {
        setControllerStatus("Stopped");
      }
    } catch (error) {
      console.error(error);
      setControllerStatus("Controller not reachable");
    }
  }

  async function waitForBackendReady(timeoutMs = 90000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const response = await fetch(`${CONTROLLER_URL}/status`);
      const data = await response.json();

      if (data.state === "ready" || data.ready === true) {
        setBackendState("ready");
        setControllerStatus(`Ready: ${data.label || data.engine_label || data.mode || "controller"}`);
        return data;
      }

      if (data.state === "error") {
        setBackendState("error");
        throw new Error(data.last_error || "Backend failed to start");
      }

      setBackendState("starting");
      await new Promise((resolve) => window.setTimeout(resolve, 500));
    }
    throw new Error("Backend startup timed out");
  }

  async function switchEngine(nextEngine: Engine) {
    if (isSwitchingEngine) return;

    const wasRecording = isRecording;

    setIsSwitchingEngine(true);
    setBackendState("starting");

    const label =
      nextEngine === "gpt"
        ? "GPT"
        : nextEngine === "qwen"
        ? "Qwen"
        : "Helsinki-NLP";

    setControllerStatus(`Switching to ${label}...`);

    // These socket closures are intentional. Disable automatic recovery first,
    // otherwise the old backend can reconnect while it is being replaced.
    keepDataSocketAliveRef.current = false;
    keepTranslationSocketAliveRef.current = false;

    stopDataReconnectTimer();
    stopTranslationReconnectTimer();
    stopTranslationHeartbeat();

    dataSocketRef.current?.close();
    dataSocketRef.current = null;

    translationSocketRef.current?.close();
    translationSocketRef.current = null;

    setSttConnected(false);
    setTranslatorConnected(false);

    try {
      const response = await fetch(`${CONTROLLER_URL}/switch-engine`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine: nextEngine }),
      });

      const data = await response.json();

      if (!response.ok || data.error) {
        throw new Error(data.error || `HTTP ${response.status}`);
      }

      setEngine(nextEngine);
      setControllerStatus(`Starting ${data.engine_label || label}…`);

      await waitForBackendReady();

      if (wasRecording) {
        keepDataSocketAliveRef.current = true;
        keepTranslationSocketAliveRef.current = true;
      
        await connectToTranslationSocketWithRetry();
        await connectToDataSocket();
      }
    } catch (error) {
      console.error(error);

      setControllerStatus(
        `Engine switch failed: ${
          error instanceof Error ? error.message : String(error)
        }`
      );

      if (wasRecording) {
        keepDataSocketAliveRef.current = true;
        keepTranslationSocketAliveRef.current = true;

        scheduleDataReconnect();
        scheduleTranslationReconnect();
      }

      await fetchControllerStatus();
    } finally {
      setIsSwitchingEngine(false);
    }
  }

  async function switchLanguageMode(mode: LanguageMode) {
    if (backendState !== "ready" || isSwitchingEngine || isSwitchingMode) return;

    setIsSwitchingMode(true);
    setControllerStatus("Switching language…");

    try {
      const response = await fetch(`${CONTROLLER_URL}/switch-mode`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode }),
      });

      const data = await response.json();

      if (!response.ok || data.error) {
        throw new Error(data.error || `HTTP ${response.status}`);
      }

      setLanguageMode(mode);

      // Some engines can apply the language change live.
      // Others (especially Helsinki) may restart and return "starting".
      if (data.state === "starting") {
        setBackendState("starting");

        if (isRecording) {
          // The restart is intentional, so pause automatic socket recovery
          // before closing the old sockets.
          keepDataSocketAliveRef.current = false;
          keepTranslationSocketAliveRef.current = false;

          stopDataReconnectTimer();
          stopTranslationReconnectTimer();
          stopTranslationHeartbeat();

          dataSocketRef.current?.close();
          dataSocketRef.current = null;

          translationSocketRef.current?.close();
          translationSocketRef.current = null;

          setSttConnected(false);
          setTranslatorConnected(false);
        }

        await waitForBackendReady();

        if (isRecording) {
          keepDataSocketAliveRef.current = true;
          keepTranslationSocketAliveRef.current = true;

          await connectToTranslationSocketWithRetry();
          await connectToDataSocket();
        }
      } else {
        setBackendState("ready");
        setControllerStatus(`Ready: ${data.label || data.mode}`);
      }
    } catch (error) {
      console.error(error);

      setControllerStatus(
        `Failed to switch language: ${
          error instanceof Error ? error.message : String(error)
        }`
      );

      if (isRecording) {
        keepDataSocketAliveRef.current = true;
        keepTranslationSocketAliveRef.current = true;

        scheduleDataReconnect();
        scheduleTranslationReconnect();
      }

      await fetchControllerStatus();
    } finally {
      setIsSwitchingMode(false);
    }
  }

  async function permitAudio() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      stream.getTracks().forEach((track) => track.stop());
      alert("Microphone permission granted.");
    } catch {
      alert("Microphone permission was denied.");
    }
  }

  function stopDataReconnectTimer() {
    if (dataReconnectTimerRef.current !== null) {
      window.clearTimeout(dataReconnectTimerRef.current);
      dataReconnectTimerRef.current=null;
    }
  }

  function scheduleDataReconnect() {
    if (!keepDataSocketAliveRef.current) {
      return;
    }
  
    // Already waiting for a reconnect attempt.
    if (dataReconnectTimerRef.current !== null) {
      return;
    }
  
    setSttConnected(false);
    setControllerStatus("Reconnecting audio channel...");
  
    dataReconnectTimerRef.current = window.setTimeout(async () => {
      dataReconnectTimerRef.current = null;

      if (!keepDataSocketAliveRef.current) {
        return;
      }
  
      try {
        await connectToDataSocket();
  
        console.log(
          "[audio websocket] reconnected"
        );
      } catch (error) {
        console.warn(
          "[audio websocket] reconnect failed",
          error
        );
  
        scheduleDataReconnect();
      }
    }, DATA_RECONNECT_MS);
  }

  function connectToDataSocket() {
    const existing = dataSocketRef.current;
  
    if (existing?.readyState === WebSocket.OPEN) {
      setSttConnected(true);
      return Promise.resolve(existing);
    }
  
    return new Promise<WebSocket>((resolve, reject) => {
      const socket = new WebSocket(DATA_URL);
  
      dataSocketRef.current = socket;
  
      socket.onopen = () => {
        console.log("[audio websocket] connected");
  
        setSttConnected(true);
        resolve(socket);
      };
  
      socket.onmessage = (event) => {
        try {
          const message = JSON.parse(event.data);
          const type = String(message.type || "").toLowerCase();
  
          const sourceText =
            message.source_text ||
            message.source ||
            message.transcript ||
            message.transcription ||
            message.text ||
            message.fi ||
            message.finnish ||
            "";

          if (normalizeSpaces(sourceText)) {
            setAsrSeen(true);
          }
  
          if (
            type === "realtime" ||
            type === "partial" ||
            type === "interim"
          ) {
            setRealtimeText(sourceText || "");
            return;
          }
  
          if (
            type === "fullsentence" ||
            type === "final" ||
            type === "transcript" ||
            type === "transcription" ||
            type === "source"
          ) {
            const text = normalizeSpaces(sourceText);
            if (!text) return;
  
            transcriptRef.current = mergeSourceText(
              transcriptRef.current,
              text
            );
  
            setTranscript(transcriptRef.current);
            setRealtimeText("");
            return;
          }
  
          if (sourceText) {
            setRealtimeText(sourceText);
          }
        } catch {
          const text = normalizeSpaces(String(event.data || ""));
  
          if (text) {
            setRealtimeText(text);
          }
        }
      };
  
      socket.onerror = (error) => {
        console.warn(
          "[audio websocket] error",
          error
        );
  
        setSttConnected(false);
  
        reject(error);
      };
  
      socket.onclose = () => {
        console.warn(
          "[audio websocket] disconnected"
        );
  
        // Ignore a late close event from an old socket.
        if (dataSocketRef.current !== socket) {
          return;
        }
  
        dataSocketRef.current = null;
  
        setSttConnected(false);
  
        scheduleDataReconnect();
      };
    });
  }

  function stopTranslationHeartbeat() {
    if (translationHeartbeatTimerRef.current !== null) {
      window.clearInterval(translationHeartbeatTimerRef.current);
      translationHeartbeatTimerRef.current = null;
    }
  }
  
  function stopTranslationReconnectTimer() {
    if (translationReconnectTimerRef.current !== null) {
      window.clearTimeout(translationReconnectTimerRef.current);
      translationReconnectTimerRef.current = null;
    }
  }
  
  function startTranslationHeartbeat(socket: WebSocket) {
    stopTranslationHeartbeat();
  
    lastTranslationPongRef.current = Date.now();
  
    const heartbeat = () => {
      // Ignore an old socket that has already been replaced.
      if (translationSocketRef.current !== socket) {
        return;
      }
  
      if (socket.readyState !== WebSocket.OPEN) {
        return;
      }
  
      const timeSincePong =
        Date.now() - lastTranslationPongRef.current;
  
      if (
        timeSincePong >
        TRANSLATION_HEARTBEAT_TIMEOUT_MS
      ) {
        console.warn(
          "[translation websocket] heartbeat timeout"
        );
  
        setTranslatorConnected(false);
  
        // onclose will trigger the reconnect.
        socket.close();
  
        return;
      }
  
      socket.send(
        JSON.stringify({
          type: "ping",
          timestamp: Date.now(),
        })
      );
    };
  
    // Send one immediately.
    heartbeat();
  
    translationHeartbeatTimerRef.current =
      window.setInterval(
        heartbeat,
        TRANSLATION_HEARTBEAT_MS
      );
  }

  function scheduleTranslationReconnect() {
    if (!keepTranslationSocketAliveRef.current) {
      return;
    }
  
    // Don't create multiple reconnect timers.
    if (translationReconnectTimerRef.current !== null) {
      return;
    }
  
    setTranslatorConnected(false);
    setControllerStatus("Reconnecting subtitle channel...");
  
    translationReconnectTimerRef.current =
      window.setTimeout(async () => {
        translationReconnectTimerRef.current = null;
  
        if (!keepTranslationSocketAliveRef.current) {
          return;
        }
  
        try {
          await connectToTranslationSocket();
  
          console.log(
            "[translation websocket] reconnected"
          );
        } catch (error) {
          console.warn(
            "[translation websocket] reconnect failed",
            error
          );
  
          // Try again.
          scheduleTranslationReconnect();
        }
      }, TRANSLATION_RECONNECT_MS);
  }

  function connectToTranslationSocket() {
    const existing = translationSocketRef.current;

    if (existing?.readyState === WebSocket.OPEN) {
      setTranslatorConnected(true);
      return Promise.resolve(existing);
    }

    return new Promise<WebSocket>((resolve, reject) => {
      const socket = new WebSocket(TRANSLATION_URL);
      translationSocketRef.current = socket;

      socket.onopen = () => {
        console.log("[translation websocket] connected");
      
        setTranslatorConnected(true);
      
        lastTranslationPongRef.current = Date.now();
      
        startTranslationHeartbeat(socket);
      
        resolve(socket);
      };

      socket.onmessage = (event) => {
        try {
          const message: TranslationMessage = JSON.parse(event.data);

          if (message.type === "hello") {
            console.log(
              "[translation websocket] server handshake received"
            );
          
            lastTranslationPongRef.current = Date.now();
            setTranslatorConnected(true);
            return;
          }
          
          if (message.type === "pong") {
            lastTranslationPongRef.current = Date.now();
            setTranslatorConnected(true);
            return;
          }

          if (message.source_language) setSourceLanguage(normalizeLanguage(message.source_language));
          if (message.target_language) setTargetLanguage(normalizeLanguage(message.target_language));

          const sourceFromTranslation =
            message.source_text ||
            message.source ||
            message.transcript ||
            message.transcription ||
            message.fi ||
            message.finnish ||
            "";

          if (sourceFromTranslation.trim()) {
            setAsrSeen(true);

            transcriptRef.current = mergeSourceText(
              transcriptRef.current,
              sourceFromTranslation
            );
            setTranscript(transcriptRef.current);
          }

          if (message.type === "bilingual") {
            const srcLang = normalizeLanguage(message.source_language || "");
            const tgtLang = normalizeLanguage(message.target_language || "");
            const srcText = normalizeSpaces(message.source_text || "");
            const tgtText = normalizeSpaces(message.translation || "");

            // Keep full finalized history for Copy.
            if (srcLang && srcText) addToLanguageColumn(srcLang, srcText);
            if (tgtLang && tgtText) addToLanguageColumn(tgtLang, tgtText);

            // This bilingual packet finalizes the same backend utterance whose
            // subtitle chunks were just queued. Attach its ORIGINAL transcript
            // to that utterance so split view follows the target FIFO/page.
            const finalizedUtteranceId = backendUtteranceIdRef.current;

            if (srcText) {
              sourceByUtteranceRef.current.set(
                finalizedUtteranceId,
                srcText
              );

              if (
                activePageUtteranceIdRef.current === finalizedUtteranceId
              ) {
                setSourcePageText(srcText);
              }
            }

            // The next subtitle packet belongs to a new backend utterance.
            backendUtteranceIdRef.current += 1;

            // Backend starts a fresh visible translation buffer for
            // the next utterance after finalization.
            backendVisibleTranslationRef.current = "";
          }

          if (message.type === "translation") {
            // Backend sends appended_en here.
            //
            // Do NOT merge, diff, normalize, lowercase, or punctuation-fix it.
            // The backend immediately follows this with a "subtitle" packet
            // containing the exact immutable full visible translation.
            setLiveSubtitle("");
            return;
          }

          if (message.type === "subtitle") {
            if (message.clear) {
              setLiveSubtitle("");
              return;
            }

            const fullVisible = message.text || "";
            if (!fullVisible.trim()) return;

            const previousVisible =
              backendVisibleTranslationRef.current;

            let exactNewText = "";

            if (
              previousVisible &&
              fullVisible.startsWith(previousVisible)
            ) {
              exactNewText = fullVisible.slice(
                previousVisible.length
              );
            } else if (!previousVisible) {
              // Genuine beginning of a new backend utterance.
              exactNewText = fullVisible;
            } else if (fullVisible !== previousVisible) {
              // Backend revised something that is already visible.
              // The scrolling UI is immutable, so don't type the
              // whole sentence again.
              console.warn(
                "[subtitle] Ignoring non-prefix visible rewrite",
                {
                  previousVisible,
                  fullVisible,
                },
              );
            
              backendVisibleTranslationRef.current =
                fullVisible;
            
              setLiveSubtitle(fullVisible);
            
              return;
            }

            backendVisibleTranslationRef.current = fullVisible;
            setLiveSubtitle(fullVisible);

            if (exactNewText) {
              let textToReveal = exactNewText;
            
              // Backend starts fullVisible from character 0 again
              // for every new utterance. Add one visual space
              // between utterances in our growing paragraph.
              if (
                !previousVisible &&
                translationRef.current &&
                !/^\s/.test(textToReveal)
              ) {
                textToReveal = ` ${textToReveal}`;
              }
            
              translationRef.current += textToReveal;
            
              revealCommittedTranslation(
                textToReveal,
                backendUtteranceIdRef.current,
              );
            }
          }
        } catch {
          const exactText = String(event.data || "");
          if (!exactText.trim()) return;

          translationRef.current += exactText;
          revealCommittedTranslation(
            exactText,
            backendUtteranceIdRef.current
          );
        }
      };

      socket.onerror = (error) => {
        console.warn(
          "[translation websocket] error",
          error
        );
      
        setTranslatorConnected(false);
      
        reject(error);
      };

      socket.onclose = () => {
        console.warn(
          "[translation websocket] disconnected"
        );

        // Ignore a late close event from a socket that has already been replaced.
        if (translationSocketRef.current !== socket) {
          return;
        }

        translationSocketRef.current = null;

        stopTranslationHeartbeat();
        setTranslatorConnected(false);

        scheduleTranslationReconnect();
      };
    });
  }

  async function connectToTranslationSocketWithRetry(
    attempts = 20,
    delayMs = 300,
  ): Promise<WebSocket> {
    let lastError: unknown = null;

    for (let attempt = 1; attempt <= attempts; attempt++) {
      try {
        const existing = translationSocketRef.current;
        if (existing?.readyState === WebSocket.OPEN) {
          setTranslatorConnected(true);
          return existing;
        }

        return await connectToTranslationSocket();
      } catch (error) {
        lastError = error;
        setTranslatorConnected(false);

        if (attempt < attempts) {
          await new Promise((resolve) => window.setTimeout(resolve, delayMs));
        }
      }
    }

    throw lastError instanceof Error
      ? lastError
      : new Error("Translation WebSocket did not become ready.");
  }

  function sendAudioChunk(audioData: Float32Array, sampleRate: number) {
    const socket = dataSocketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return;

    const pcm16Data = new Int16Array(audioData.length);
    for (let i = 0; i < audioData.length; i++) {
      pcm16Data[i] = Math.max(-1, Math.min(1, audioData[i])) * 0x7fff;
    }

    const metadata = JSON.stringify({ sampleRate });
    const metadataBuffer = new TextEncoder().encode(metadata);
    const metadataLength = new Uint32Array([metadataBuffer.byteLength]);

    const message = new Uint8Array(metadataLength.byteLength + metadataBuffer.byteLength + pcm16Data.byteLength);
    message.set(new Uint8Array(metadataLength.buffer), 0);
    message.set(metadataBuffer, metadataLength.byteLength);
    message.set(new Uint8Array(pcm16Data.buffer), metadataLength.byteLength + metadataBuffer.byteLength);
    socket.send(message);
  }


  function targetPageOverflows() {
    const panel = contentPanelRef.current;
    if (!panel) return false;

    const target = panel.querySelector(
      ".subtitle-flow-target"
    ) as HTMLElement | null;

    if (!target) return false;

    const targetContainer =
      target.parentElement as HTMLElement | null;

    if (!targetContainer) return false;

    const targetRect = target.getBoundingClientRect();
    const containerRect = targetContainer.getBoundingClientRect();

    // Always measure the DOM after the CURRENT font size has painted.
    const reserve = Math.max(12, subtitleFontSize * 0.35);
    const availableHeight = Math.max(
      0,
      containerRect.bottom - targetRect.top - reserve
    );

    return (
      targetRect.height > availableHeight + 0.5 ||
      targetRect.bottom > containerRect.bottom - reserve + 0.5
    );
  }

  function autoScrollIfNeeded() {
    const panel = contentPanelRef.current;
    if (!panel) return;
  
    if (panel.scrollHeight <= panel.clientHeight + 1) {
      return;
    }
  
    panel.scrollTo({
      top: panel.scrollHeight,
      behavior: "smooth",
    });
  }

  function revealCommittedTranslation(
    text: string,
    utteranceId: number,
  ) {
    const items = buildSentenceRevealQueue(
      text,
      utteranceId,
    );
  
    if (!items.length) return;
  
    // Backend can give us 1 word or 30 words.
    // Everything enters the same FIFO first.
    revealQueueRef.current.push(...items);
  
    // Only one consumer may type at once.
    if (revealRunningRef.current) {
      return;
    }
  
    revealRunningRef.current = true;
  
    const revealNext = () => {
      const next = revealQueueRef.current.shift();
  
      if (!next) {
        revealTimerRef.current = null;
        revealRunningRef.current = false;
        return;
      }
  
      // Never clear the previous paragraph.
      pageTextRef.current += next.text;
  
      setTranslation(pageTextRef.current);
  
      // Wait until React has actually drawn the new word,
      // then move down if necessary.
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
          autoScrollIfNeeded();
        });
      });
  
      if (revealQueueRef.current.length > 0) {
        revealTimerRef.current =
          window.setTimeout(
            revealNext,
            next.delayAfter,
          );
      } else {
        revealTimerRef.current = null;
        revealRunningRef.current = false;
      }
    };
  
    revealNext();
  }

  function adjustSubtitleFontSize(delta: number) {
    setSubtitleFontSize((current) =>
      Math.min(
        MAX_SUBTITLE_FONT_SIZE,
        Math.max(MIN_SUBTITLE_FONT_SIZE, current + delta)
      )
    );
  }

  async function startRecording() {
    if (backendState !== "ready") {
      alert("Please wait until the selected translation engine shows Ready.");
      return;
    }

    try {
      setSeconds(0);
      setRealtimeText("");
      setTranscript("");
      setTranslation("");
      setLiveSubtitle("");
      setFinnishText("");
      setEnglishText("");
      setAudioSignalSeen(false);
      setAsrSeen(false);
      lastAudioSignalCheckRef.current = 0;
      transcriptRef.current = "";
      translationRef.current = "";
      backendVisibleTranslationRef.current = "";
      finnishTextRef.current = "";
      englishTextRef.current = "";
      revealQueueRef.current = [];
      revealRunningRef.current = false;
      completedPageWaitingRef.current = false;
      pageTextRef.current = "";
      currentPageItemsRef.current = [];
      revealNextRef.current = null;
      backendUtteranceIdRef.current = 1;
      sourceByUtteranceRef.current.clear();
      activePageUtteranceIdRef.current = null;
      setSourcePageText("");

      if (revealTimerRef.current !== null) {
        window.clearTimeout(revealTimerRef.current);
        revealTimerRef.current = null;
        revealRunningRef.current = false;
      }

      keepTranslationSocketAliveRef.current = true;
      keepDataSocketAliveRef.current = true;

      setControllerStatus("Connecting subtitle channel...");

      const translationSocket =
        await connectToTranslationSocketWithRetry();
      
      translationSocket.send(
        JSON.stringify({
          type: "session_start",
        }),
      );
      
      await connectToDataSocket();

      setControllerStatus(`Ready: ${engine === "gpt" ? "GPT" : engine === "qwen" ? "Qwen" : "Helsinki-NLP"} · ${languageMode}`);

      const audioContext = new AudioContext();
      const mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });

      const audioTrack = mediaStream.getAudioTracks()[0];

      if (!audioTrack) {
        throw new Error("No microphone audio track was provided.");
      }

      setMicrophoneConnected(true);

      audioTrack.onended = () => {
        console.warn("[microphone] audio track ended");
        setMicrophoneConnected(false);
        setControllerStatus("Microphone disconnected");
      };

      const input = audioContext.createMediaStreamSource(mediaStream);
      const mediaProcessor = audioContext.createScriptProcessor(1024, 1, 1);

      mediaProcessor.onaudioprocess = (event) => {
        const audioData = event.inputBuffer.getChannelData(0);

        // Preflight only: confirm that the browser is receiving a real audio
        // signal. This is NOT VAD and does not change what we send to Whisper.
        const now = performance.now();
        if (now - lastAudioSignalCheckRef.current >= 200) {
          lastAudioSignalCheckRef.current = now;

          let sumSquares = 0;
          for (let i = 0; i < audioData.length; i++) {
            sumSquares += audioData[i] * audioData[i];
          }

          const rms = Math.sqrt(sumSquares / audioData.length);

          // Sticky for the current recording session: once useful audio has
          // been observed, keep the preflight check green.
          if (rms > 0.002) {
            setAudioSignalSeen(true);
          }
        }

        sendAudioChunk(audioData, audioContext.sampleRate);
      };

      input.connect(mediaProcessor);
      mediaProcessor.connect(audioContext.destination);

      audioContextRef.current = audioContext;
      mediaStreamRef.current = mediaStream;
      mediaProcessorRef.current = mediaProcessor;
      setIsRecording(true);
    } catch (error) {
      console.error(error);
      alert(`Could not start recording: ${(error as Error).message || error}`);
      stopRecording();
    }
  }

  function stopRecording() {
    // User intentionally pressed Stop.
    // Neither socket should reconnect.
    const translationSocket =
      translationSocketRef.current;

    if (
      translationSocket &&
      translationSocket.readyState === WebSocket.OPEN
    ) {
      translationSocket.send(
        JSON.stringify({
          type: "session_stop",
        }),
      );
    }

    keepDataSocketAliveRef.current = false;
    keepTranslationSocketAliveRef.current = false;

    stopDataReconnectTimer();
    stopTranslationReconnectTimer();
    stopTranslationHeartbeat();
  
    mediaProcessorRef.current?.disconnect();
    mediaProcessorRef.current = null;
  
    audioContextRef.current?.close();
    audioContextRef.current = null;
  
    mediaStreamRef.current
      ?.getTracks()
      .forEach((track) => track.stop());
  
    mediaStreamRef.current = null;
  
    dataSocketRef.current?.close();
    dataSocketRef.current = null;
  
    translationSocketRef.current?.close();
    translationSocketRef.current = null;
  
    setMicrophoneConnected(false);
    setSttConnected(false);
    setTranslatorConnected(false);

    setIsRecording(false);
  }

  function reflowCurrentPageAfterLayoutChange() {
    autoScrollIfNeeded();
  }

  function clearAll() {
    stopRecording();
    setSeconds(0);
    setRealtimeText("");
    setTranscript("");
    setTranslation("");
    setLiveSubtitle("");
    setSourceLanguage("");
    setTargetLanguage("");
    setFinnishText("");
    setEnglishText("");
    setSourcePageText("");
    transcriptRef.current = "";
    translationRef.current = "";
    backendVisibleTranslationRef.current = "";
    finnishTextRef.current = "";
    englishTextRef.current = "";
    revealQueueRef.current = [];
    revealRunningRef.current = false;
    completedPageWaitingRef.current = false;
    pageTextRef.current = "";
    currentPageItemsRef.current = [];
    revealNextRef.current = null;
    backendUtteranceIdRef.current = 1;
    sourceByUtteranceRef.current.clear();
    activePageUtteranceIdRef.current = null;

    if (revealTimerRef.current !== null) {
      window.clearTimeout(revealTimerRef.current);
      revealTimerRef.current = null;
    }
  }

  async function copyAll() {
    const text = viewMode === "split"
      ? `${finnishText}\n\n${englishText}`
      : translationRef.current;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      alert("Copy failed.");
    }
  }

  async function toggleReadingFullscreen() {
    const panel = contentPanelRef.current;
    if (!panel) return;

    try {
      if (document.fullscreenElement === panel) {
        await document.exitFullscreen();
        return;
      }

      if (document.fullscreenElement) {
        await document.exitFullscreen();
      }

      await panel.requestFullscreen();
    } catch (error) {
      console.error("[fullscreen] failed", error);
    }
  }


  const detectedSource =
    sourceLanguage ||
    (languageMode === "fi-en" ? "fi" : "en");

  const detectedTarget =
    targetLanguage ||
    (languageMode === "fi-en" ? "en" : "fi");

  // Split view follows the SAME reveal/page clock on both sides:
  // target = current paged translation;
  // source = original transcript paired with that backend utterance.
  const leftDisplayText =
    languageMode === "en-fi" ? translation : sourcePageText;

  const rightDisplayText =
    languageMode === "fi-en" ? translation : sourcePageText;


  const statusText = isRecording
    ? !microphoneConnected
      ? "MICROPHONE LOST"
      : sttConnected && translatorConnected
      ? "LIVE"
      : "CONNECTING"
    : "STANDBY";

  const backendPreflight =
    backendState === "ready"
      ? "✓"
      : backendState === "starting"
      ? "…"
      : "✗";

  const microphonePreflight = !isRecording
    ? "—"
    : microphoneConnected
    ? "✓"
    : "✗";

  const audioSocketPreflight = !isRecording
    ? "—"
    : sttConnected
    ? "✓"
    : "✗";

  const translationSocketPreflight = !isRecording
    ? "—"
    : translatorConnected
    ? "✓"
    : "✗";

  const audioSignalPreflight = !isRecording
    ? "—"
    : audioSignalSeen
    ? "✓"
    : "…";

  const asrPreflight = !isRecording
    ? "—"
    : asrSeen
    ? "✓"
    : "…";

  return (
    <main className="app-shell">
      <style>{`
        @keyframes subtitleFlowWordIn {
          from {
            opacity: 0;
          }
          to {
            opacity: 1;
          }
        }

        /* Keep every toolbar button reachable in narrow/tiled windows. */
        .control-strip {
          display: flex !important;
          flex-wrap: wrap !important;
          align-items: center !important;
          gap: 8px !important;
          row-gap: 8px !important;
          min-width: 0 !important;
          overflow: visible !important;
        }

        .control-strip > * {
          flex-shrink: 0;
        }

        .control-strip .control-spacer {
          flex: 1 1 24px !important;
          min-width: 0 !important;
        }

        .engine-section,
        .engine-selector,
        .header-right {
          flex-wrap: wrap !important;
        }

        @media (max-width: 1050px) {
          .control-strip .control-spacer {
            display: none !important;
          }

          .control-strip {
            justify-content: flex-start !important;
          }
        }

        @media (max-width: 760px) {
          .control-divider {
            display: none !important;
          }

          .direction-selector {
            flex: 1 1 auto !important;
          }

          .utility-button,
          .direction-selector button,
          .engine-selector button {
            white-space: nowrap;
          }
        }

        /* Force subtitles to begin at the TOP and grow DOWNWARD.
           These override the existing app CSS that vertically anchors
           reading content toward the bottom. */
          .reading-panel {
            justify-content: flex-start !important;
            align-content: flex-start !important;
            align-items: stretch !important;

            overflow-x: hidden !important;
            overflow-y: auto !important;

            scroll-behavior: smooth;
            overscroll-behavior: contain;
            touch-action: pan-y;
          }

        .split-content {
          align-items: flex-start !important;
          align-content: flex-start !important;
          justify-content: flex-start !important;
        }

        .language-column {
          justify-content: flex-start !important;
          align-items: stretch !important;
          align-content: flex-start !important;
        }

        .single-content {
          justify-content: flex-start !important;
          align-items: stretch !important;
          align-content: flex-start !important;
        }

      .split-content,
      .language-column,
      .single-content {
        min-height: 0;
        overflow: visible !important;
      }

        .subtitle-flow-text {
          display: block;
          width: 100%;
          margin-top: 0;
          align-self: flex-start !important;
          line-height: 1.48;
          font-weight: inherit;
          color: inherit;
          text-align: left;
          overflow-wrap: anywhere;
        }

        .subtitle-flow-sentence {
          display: block;
          margin: 0 0 0.34em 0;
        }

        .subtitle-flow-sentence:last-child {
          margin-bottom: 0;
        }

        .subtitle-flow-word {
          display: inline;
          opacity: 1;
          animation: subtitleFlowWordIn 260ms ease-out both;
        }

        @media (prefers-reduced-motion: reduce) {
          .subtitle-flow-word {
            animation: none;
          }
        }
      `}</style>
      <header className="top-header">
        <div className="brand-section">
          <div className="logo-orb">
            <img src={logoBlue} alt="RoboAI bear logo" />
          </div>
          <div>
            <h1>Live Translation</h1>
            <div className="status-line">
              <span className={`status-dot ${isRecording ? "live" : ""}`} />
              <span>{statusText}</span>
            </div>
          </div>
        </div>

        <div className="header-right">
          <button
            className="theme-button"
            onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
          >
            {theme === "dark" ? "☀ Light" : "◐ Dark"}
          </button>

          {!isRecording ? (
            <button className="start-button" onClick={startRecording} disabled={backendState !== "ready" || isSwitchingEngine}>
              <span className="play-icon">▶</span>
              Start
            </button>
          ) : (
            <button className="start-button stop-button" onClick={stopRecording}>
              <span className="play-icon">■</span>
              Stop
            </button>
          )}
        </div>
      </header>

      <section className="engine-section">
        <span className="engine-title">ENGINE</span>
        <div className="engine-selector">
          <button
            className={engine === "gpt" ? "active" : ""}
            disabled={backendState !== "ready" || isSwitchingEngine || isSwitchingMode}
            onClick={() => switchEngine("gpt")}
          >
            GPT
          </button>

          <button
            className={engine === "qwen" ? "active" : ""}
            disabled={backendState !== "ready" || isSwitchingEngine || isSwitchingMode}
            onClick={() => switchEngine("qwen")}
          >
            Qwen
          </button>

          <button
            className={engine === "helsinki" ? "active" : ""}
            disabled={backendState !== "ready" || isSwitchingEngine || isSwitchingMode}
            onClick={() => switchEngine("helsinki")}
          >
            Helsinki-NLP
          </button>
        </div>
      </section>

      <section className="control-strip">
        <div className="direction-selector">
          <button className={languageMode === "fi-en" ? "active" : ""} disabled={backendState !== "ready" || isSwitchingMode || isSwitchingEngine} onClick={() => switchLanguageMode("fi-en")}>
            FI → EN
          </button>
          <button className={languageMode === "en-fi" ? "active" : ""} disabled={backendState !== "ready" || isSwitchingMode || isSwitchingEngine} onClick={() => switchLanguageMode("en-fi")}>
            EN → FI
          </button>
        </div>

        <div className="control-divider" />
        <div className="time-control"><span>◷</span><strong>{formatTime(seconds)}</strong></div>
        <div className="control-spacer" />

        <button
          className={`utility-button view-toggle ${viewMode === "split" ? "selected" : ""}`}
          onClick={() => setViewMode((prev) => (prev === "split" ? "single" : "split"))}
        >
          {viewMode === "split" ? "▣ Split view" : "□ Single view"}
        </button>

        <button
          className="utility-button"
          onClick={() => adjustSubtitleFontSize(-SUBTITLE_FONT_SIZE_STEP)}
          disabled={subtitleFontSize <= MIN_SUBTITLE_FONT_SIZE}
          title="Decrease subtitle font size"
        >
          A−
        </button>

        <span
          style={{
            minWidth: "48px",
            textAlign: "center",
            fontVariantNumeric: "tabular-nums",
          }}
          title="Subtitle font size"
        >
          {subtitleFontSize}px
        </span>

        <button
          className="utility-button"
          onClick={() => adjustSubtitleFontSize(SUBTITLE_FONT_SIZE_STEP)}
          disabled={subtitleFontSize >= MAX_SUBTITLE_FONT_SIZE}
          title="Increase subtitle font size"
        >
          A+
        </button>

        <button
          className="utility-button"
          onClick={toggleReadingFullscreen}
          title="Show only the translation panel"
        >
          ⛶ Full screen
        </button>

        <button className="utility-button" onClick={copyAll}>⧉ Copy</button>
        <button className="utility-button" onClick={clearAll}>♲ Clear</button>
      </section>

      <section
        className={`reading-panel ${viewMode}`}
        ref={contentPanelRef}
      >
        {viewMode === "split" ? (
          <>
            <div className="split-labels">
              <div><span className="language-dot" />Finnish</div>
              <div><span className="language-dot" />English</div>
            </div>

            <div className="split-content">
              <article className="language-column">
                <AnimatedSubtitleText
                  text={leftDisplayText}
                  placeholder=""
                  fontSize={subtitleFontSize}
                  isTarget={languageMode === "en-fi"}
                  showPlaceholder={false}
                />
              </article>

              <article className="language-column">
                <AnimatedSubtitleText
                  text={rightDisplayText}
                  placeholder=""
                  fontSize={subtitleFontSize}
                  isTarget={languageMode === "fi-en"}
                  showPlaceholder={false}
                />
              </article>
            </div>
          </>
        ) : (
          <div className="single-content">
            <div className="single-language-label">{languageName(detectedTarget)}</div>
            <AnimatedSubtitleText
              text={translation}
              placeholder=""
              fontSize={subtitleFontSize}
              isTarget
              showPlaceholder={false}
            />
          </div>
        )}

      </section>

      <footer className="status-footer">
        <span>{controllerStatus}</span>
        <span>
          Backend {backendPreflight} · Mic {microphonePreflight} · 8888 {audioSocketPreflight} · 8899 {translationSocketPreflight} · Audio {audioSignalPreflight} · ASR {asrPreflight}
        </span>
        <span>Engine: {engine === "gpt" ? "GPT" : engine === "qwen" ? "Qwen" : "Helsinki-NLP"}</span>
      </footer>
    </main>
  );
}
