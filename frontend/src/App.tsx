import { useEffect, useMemo, useRef, useState } from "react";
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

function splitSentences(text = "") {
  return (text.match(/[^.!?]+[.!?]+|[^.!?]+$/g) || []).map((s) => s.trim()).filter(Boolean);
}

function splitOldAndCurrent(text = "", currentCount = 3) {
  const parts = splitSentences(text);
  if (parts.length <= currentCount) return { oldText: "", currentText: text.trim() };
  return {
    oldText: parts.slice(0, -currentCount).join(" "),
    currentText: parts.slice(-currentCount).join(" "),
  };
}

function normalizeSpaces(text = "") {
  return text.replace(/\s+/g, " ").trim();
}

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

const REVEAL_WORDS_PER_STEP = 2;
const REVEAL_STEP_MS = 55;

function splitIntoRevealChunks(text = "") {
  const words = normalizeSpaces(text).split(" ").filter(Boolean);
  const chunks: string[] = [];

  for (let i = 0; i < words.length; i += REVEAL_WORDS_PER_STEP) {
    chunks.push(words.slice(i, i + REVEAL_WORDS_PER_STEP).join(" "));
  }

  return chunks;
}

export default function App() {
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem("translation-theme") as Theme) || "dark");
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

  // ONLY for stable split-view columns.
  const [finnishText, setFinnishText] = useState("");
  const [englishText, setEnglishText] = useState("");

  const [controllerStatus, setControllerStatus] = useState("Checking controller...");
  const [backendState, setBackendState] = useState<"stopped" | "starting" | "ready" | "degraded" | "error">("stopped");
  const [isSwitchingMode, setIsSwitchingMode] = useState(false);
  const [isSwitchingEngine, setIsSwitchingEngine] = useState(false);
  const [autoScroll, setAutoScroll] = useState(true);
  const [isFullscreen, setIsFullscreen] = useState(false);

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
  const finnishTextRef = useRef("");
  const englishTextRef = useRef("");
  const revealQueueRef = useRef<string[]>([]);
  const revealTimerRef = useRef<number | null>(null);
  const userScrollRef = useRef(false);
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

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("translation-theme", theme);
  }, [theme]);

  useEffect(() => {
    const handleFullscreenChange = () => {
      setIsFullscreen(
        document.fullscreenElement === contentPanelRef.current
      );
    };

    document.addEventListener("fullscreenchange", handleFullscreenChange);

    return () => {
      document.removeEventListener("fullscreenchange", handleFullscreenChange);
    };
  }, []);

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
    if (!autoScroll) return;

    const frame = window.requestAnimationFrame(() => {
      const panel = contentPanelRef.current;
      if (!panel) return;

      panel.scrollTo({
        top: panel.scrollHeight,
        behavior: "smooth",
      });
    });

    return () => window.cancelAnimationFrame(frame);
  }, [transcript, translation, realtimeText, liveSubtitle, finnishText, englishText, autoScroll]);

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

          // ONLY NEW LOGIC:
          // final bilingual packets are placed into fixed language columns.
          if (message.type === "bilingual") {
            const srcLang = normalizeLanguage(message.source_language || "");
            const tgtLang = normalizeLanguage(message.target_language || "");
            const srcText = normalizeSpaces(message.source_text || "");
            const tgtText = normalizeSpaces(message.translation || "");

            if (srcLang && srcText) addToLanguageColumn(srcLang, srcText);
            if (tgtLang && tgtText) addToLanguageColumn(tgtLang, tgtText);
          }

          if (message.type === "translation") {
            const text =
              message.translation ||
              message.text ||
              message.en ||
              message.english ||
              "";

            const clean = normalizeSpaces(text);
            if (!clean) return;

            const previous = translationRef.current;
            const merged = mergeSourceText(previous, clean);

            if (merged === previous) {
              setLiveSubtitle("");
              return;
            }

            const newPart =
              getUncommittedSuffix(previous, merged) || clean;

            translationRef.current = merged;
            setLiveSubtitle("");

            revealCommittedTranslation(newPart);
          }

          if (message.type === "subtitle") {
            if (message.clear) {
              setLiveSubtitle("");
              return;
            }

            const text = (message.text || "").trim();
            if (!text) return;

            setLiveSubtitle(text);
          }
        } catch {
          const text = String(event.data || "").trim();
          if (!text) return;
          translationRef.current = `${translationRef.current} ${text}`.trim();
          setTranslation(translationRef.current);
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

  function revealCommittedTranslation(text: string) {
    const chunks = splitIntoRevealChunks(text);
    if (!chunks.length) return;

    revealQueueRef.current.push(...chunks);

    if (revealTimerRef.current !== null) return;

    const revealNext = () => {
      const next = revealQueueRef.current.shift();

      if (!next) {
        revealTimerRef.current = null;
        return;
      }

      setTranslation((previous) =>
        normalizeSpaces(`${previous} ${next}`)
      );

      if (revealQueueRef.current.length > 0) {
        revealTimerRef.current = window.setTimeout(
          revealNext,
          REVEAL_STEP_MS
        );
      } else {
        revealTimerRef.current = null;
      }
    };

    revealNext();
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
      finnishTextRef.current = "";
      englishTextRef.current = "";
      revealQueueRef.current = [];

      if (revealTimerRef.current !== null) {
        window.clearTimeout(revealTimerRef.current);
        revealTimerRef.current = null;
      }

      keepTranslationSocketAliveRef.current = true;
      keepDataSocketAliveRef.current = true;

      setControllerStatus("Connecting subtitle channel...");

      await connectToTranslationSocketWithRetry();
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
    transcriptRef.current = "";
    translationRef.current = "";
    finnishTextRef.current = "";
    englishTextRef.current = "";
    revealQueueRef.current = [];

    if (revealTimerRef.current !== null) {
      window.clearTimeout(revealTimerRef.current);
      revealTimerRef.current = null;
    }
  }

  async function copyAll() {
    const text = viewMode === "split" ? `${finnishText}\n\n${englishText}` : translation;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      alert("Copy failed.");
    }
  }


  function handlePanelScroll() {
    if (!userScrollRef.current) return;
    setAutoScroll(false);
  }

  function handleUserWheel(event: React.WheelEvent<HTMLDivElement>) {
    userScrollRef.current = true;

    if (event.deltaY < 0) {
      setAutoScroll(false);
    }

    window.setTimeout(() => {
      userScrollRef.current = false;
    }, 120);
  }

  function handleUserTouchStart() {
    userScrollRef.current = true;
  
    // Touch scrolling means the user wants manual control.
    setAutoScroll(false);
  }
  
  function handleUserTouchEnd() {
    window.setTimeout(() => {
      userScrollRef.current = false;
    }, 120);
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

  function jumpToLive() {
    const panel = contentPanelRef.current;
    if (!panel) return;

    setAutoScroll(true);

    panel.scrollTo({
      top: panel.scrollHeight,
      behavior: "smooth",
    });
  }

  const detectedSource =
    sourceLanguage ||
    (languageMode === "fi-en" ? "fi" : "en");

  const detectedTarget =
    targetLanguage ||
    (languageMode === "fi-en" ? "en" : "fi");

  const leftParts = useMemo(() => splitOldAndCurrent(finnishText, 3), [finnishText]);
  const rightParts = useMemo(() => splitOldAndCurrent(englishText, 3), [englishText]);

  // Single view stays exactly as before: current translated output.
  const singleParts = useMemo(() => splitOldAndCurrent(translation, 3), [translation]);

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
        onScroll={handlePanelScroll}
        onWheel={handleUserWheel}
        onTouchStart={handleUserTouchStart}
        onTouchEnd={handleUserTouchEnd}
      >
        {isFullscreen && (
          <button
            onClick={toggleReadingFullscreen}
            aria-label="Exit full screen"
            title="Exit full screen"
            style={{
              position: "fixed",
              top: "16px",
              right: "16px",
              zIndex: 1000,
              padding: "10px 14px",
              borderRadius: "8px",
              border: "1px solid currentColor",
              background: "rgba(20, 20, 20, 0.72)",
              color: "white",
              cursor: "pointer",
              backdropFilter: "blur(8px)",
            }}
          >
            ✕ Exit full screen
          </button>
        )}

        {viewMode === "split" ? (
          <>
            <div className="split-labels">
              <div><span className="language-dot" />Finnish</div>
              <div><span className="language-dot" />English</div>
            </div>

            <div className="split-content">
              <article className="language-column">
                <div className="reading-text">
                  {leftParts.oldText && <span className="old-copy">{leftParts.oldText} </span>}
                  <span className="active-copy">
                    {leftParts.currentText || "Waiting for Finnish…"}
                  </span>
                </div>
              </article>

              <article className="language-column">
                <div className="reading-text">
                  {rightParts.oldText && <span className="old-copy">{rightParts.oldText} </span>}
                  <span className="active-copy">
                    {rightParts.currentText || "Waiting for English…"}
                  </span>
                </div>
              </article>
            </div>
          </>
        ) : (
          <div className="single-content">
            <div className="single-language-label">{languageName(detectedTarget)}</div>
            <div className="single-reading">
              {singleParts.oldText && <span className="old-copy">{singleParts.oldText} </span>}
              <span className="active-copy">
                {singleParts.currentText || "Translation will appear here…"}
              </span>
            </div>
          </div>
        )}

        {!autoScroll && (
          <button className="jump-live-button" onClick={jumpToLive}>↓ Jump to live</button>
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
