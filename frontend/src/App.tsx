import { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";
import logoBlue from "./logo-blue.png";
import { DATA_URL, TRANSLATION_URL, CONTROLLER_URL } from "./constants/urls";

type Theme = "dark" | "light";
type ViewMode = "single" | "split";
type LanguageMode = "auto" | "fi-en" | "en-fi";
type Engine = "gpt" | "qwen" | "helsinki";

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

// A live/growing message often contains words that are already committed.
// Render only the genuinely new suffix so bold + faded text never repeats.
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

  // If the whole live candidate already exists at the end of committed text,
  // there is nothing provisional left to show.
  if (previewNorm.length <= baseNorm.length) {
    const tail = baseNorm.slice(-previewNorm.length);
    if (tail.every((word, i) => word === previewNorm[i])) {
      return "";
    }
  }

  // If the backend sends full cumulative text, strip the committed prefix.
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

  // Normal streaming case:
  // find the largest word-level overlap between the END of committed text
  // and the START of the live candidate. Punctuation/case differences do not
  // matter, e.g. "sector" matches "sector,".
  const maxOverlap = Math.min(baseNorm.length, previewNorm.length);

  for (let size = maxOverlap; size >= 1; size--) {
    let matches = true
    for (let i = 0; i < size; i++) {
      if (baseNorm[baseNorm.length - size + i] !== previewNorm[i]) {
        matches = false
        break
      }
    }

    if (matches) {
      return previewWords.slice(size).join(" ");
    }
  }

  return preview;
}

// Update source transcript safely when a backend sends cumulative source text.
// Do not append the same source sentence twice.
function mergeSourceText(previous = "", incoming = "") {
  const oldText = normalizeSpaces(previous);
  const newText = normalizeSpaces(incoming);

  if (!newText) return oldText;
  if (!oldText) return newText;
  if (oldText === newText || oldText.endsWith(newText)) return oldText;

  // Backend may send the complete accumulated transcript.
  if (newText.startsWith(oldText)) return newText;

  // Avoid duplicated overlap at the boundary.
  const max = Math.min(oldText.length, newText.length);
  for (let size = max; size >= 1; size--) {
    if (oldText.slice(-size) === newText.slice(0, size)) {
      return normalizeSpaces(oldText + " " + newText.slice(size));
    }
  }

  return normalizeSpaces(`${oldText} ${newText}`);
}

// Visual presentation only. The backend result is already committed.
 // Reveal a small amount at a time so a long sentence does not visibly "jump"
 // into the reading panel all at once.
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
  const [languageMode, setLanguageMode] = useState<LanguageMode>("auto");
  const [engine, setEngine] = useState<Engine>("gpt");

  const [isRecording, setIsRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [sttConnected, setSttConnected] = useState(false);
  const [translatorConnected, setTranslatorConnected] = useState(false);

  const [realtimeText, setRealtimeText] = useState("");
  const [transcript, setTranscript] = useState("");
  const [translation, setTranslation] = useState("");
  const [liveSubtitle, setLiveSubtitle] = useState("");
  const [sourceLanguage, setSourceLanguage] = useState("");
  const [targetLanguage, setTargetLanguage] = useState("");

  const [controllerStatus, setControllerStatus] = useState("Checking controller...");
  const [isSwitchingMode, setIsSwitchingMode] = useState(false);
  const [isSwitchingEngine, setIsSwitchingEngine] = useState(false);
  const [autoScroll, setAutoScroll] = useState(true);

  const dataSocketRef = useRef<WebSocket | null>(null);
  const translationSocketRef = useRef<WebSocket | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const mediaProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const contentPanelRef = useRef<HTMLDivElement | null>(null);

  const transcriptRef = useRef("");
  const translationRef = useRef("");
  const revealQueueRef = useRef<string[]>([]);
  const revealTimerRef = useRef<number | null>(null);
  const userScrollRef = useRef(false);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("translation-theme", theme);
  }, [theme]);

  useEffect(() => {
    fetchControllerStatus();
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
  }, [transcript, translation, realtimeText, liveSubtitle, autoScroll]);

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

      setControllerStatus(
        data.running
          ? `Running: ${data.label || data.engine_label || data.mode || "controller"}`
          : "Stopped"
      );
    } catch (error) {
      console.error(error);
      setControllerStatus("Controller not reachable");
    }
  }

  async function switchEngine(nextEngine: Engine) {
    if (isSwitchingEngine) return;

    setIsSwitchingEngine(true);

    const label =
      nextEngine === "gpt"
        ? "GPT"
        : nextEngine === "qwen"
        ? "Qwen"
        : "Helsinki-NLP";

    setControllerStatus(`Switching to ${label}...`);

    // Disconnect from the old backend before the controller stops it.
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
      setControllerStatus(
        `Running: ${data.label || data.engine_label || label}`
      );

      // Give 8888/8899 a short moment to bind.
      await new Promise((resolve) => window.setTimeout(resolve, 900));

      if (isRecording) {
        await connectToTranslationSocket();
        await connectToDataSocket();
      }
    } catch (error) {
      console.error(error);
      setControllerStatus(
        `Engine switch failed: ${
          error instanceof Error ? error.message : String(error)
        }`
      );

      await fetchControllerStatus();
    } finally {
      setIsSwitchingEngine(false);
    }
  }

  async function switchLanguageMode(mode: LanguageMode) {
    setLanguageMode(mode);

    if (mode === "auto") {
      setControllerStatus("Auto language detection");
      return;
    }

    setIsSwitchingMode(true);
    setControllerStatus("Switching mode...");

    try {
      const response = await fetch(`${CONTROLLER_URL}/switch-mode`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode }),
      });
      const data = await response.json();
      setControllerStatus(data.error ? `Error: ${data.error}` : `Running: ${data.label || data.mode}`);
    } catch (error) {
      console.error(error);
      setControllerStatus("Failed to switch mode");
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

  function connectToDataSocket() {
    return new Promise<WebSocket>((resolve, reject) => {
      const socket = new WebSocket(DATA_URL);
      dataSocketRef.current = socket;

      socket.onopen = () => {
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

          if (type === "realtime" || type === "partial" || type === "interim") {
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

          // Unknown STT event name, but it still contains source text.
          if (sourceText) {
            setRealtimeText(sourceText);
          }
        } catch {
          // Also accept plain-text STT messages.
          const text = normalizeSpaces(String(event.data || ""));
          if (text) {
            setRealtimeText(text);
          }
        }
      };

      socket.onerror = (error) => {
        setSttConnected(false);
        reject(error);
      };

      socket.onclose = () => setSttConnected(false);
    });
  }

  function connectToTranslationSocket() {
    return new Promise<WebSocket>((resolve, reject) => {
      const socket = new WebSocket(TRANSLATION_URL);
      translationSocketRef.current = socket;

      socket.onopen = () => {
        setTranslatorConnected(true);
        resolve(socket);
      };

      socket.onmessage = (event) => {
        try {
          const message: TranslationMessage = JSON.parse(event.data);

          if (message.source_language) setSourceLanguage(normalizeLanguage(message.source_language));
          if (message.target_language) setTargetLanguage(normalizeLanguage(message.target_language));

          // Newer backends may send the committed source text together
          // with the translation instead of through the STT WebSocket.
          const sourceFromTranslation =
            message.source_text ||
            message.source ||
            message.transcript ||
            message.transcription ||
            message.fi ||
            message.finnish ||
            "";

          if (sourceFromTranslation.trim()) {
            transcriptRef.current = mergeSourceText(
              transcriptRef.current,
              sourceFromTranslation
            );
            setTranscript(transcriptRef.current);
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

            // Show long final sentences in short, fast chunks so the
            // paragraph grows smoothly instead of jumping all at once.
            revealCommittedTranslation(newPart);
          }

          if (message.type === "subtitle") {
            if (message.clear) {
              setLiveSubtitle("");
              return;
            }

            const text = (message.text || "").trim();
            if (!text) return;

            // Subtitle is provisional/live UI only.
            // Never append it to finalized translation history.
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
        setTranslatorConnected(false);
        reject(error);
      };

      socket.onclose = () => setTranslatorConnected(false);
    });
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
    try {
      setSeconds(0);
      setRealtimeText("");
      setTranscript("");
      setTranslation("");
      setLiveSubtitle("");
      transcriptRef.current = "";
      translationRef.current = "";
      revealQueueRef.current = [];

      if (revealTimerRef.current !== null) {
        window.clearTimeout(revealTimerRef.current);
        revealTimerRef.current = null;
      }

      await connectToTranslationSocket().catch(() => console.warn("Translation socket unavailable."));
      await connectToDataSocket();

      const audioContext = new AudioContext();
      const mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const input = audioContext.createMediaStreamSource(mediaStream);
      const mediaProcessor = audioContext.createScriptProcessor(1024, 1, 1);

      mediaProcessor.onaudioprocess = (event) => {
        sendAudioChunk(event.inputBuffer.getChannelData(0), audioContext.sampleRate);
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
    mediaProcessorRef.current?.disconnect();
    mediaProcessorRef.current = null;
    audioContextRef.current?.close();
    audioContextRef.current = null;
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    mediaStreamRef.current = null;
    dataSocketRef.current?.close();
    dataSocketRef.current = null;
    translationSocketRef.current?.close();
    translationSocketRef.current = null;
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
    transcriptRef.current = "";
    translationRef.current = "";
    revealQueueRef.current = [];

    if (revealTimerRef.current !== null) {
      window.clearTimeout(revealTimerRef.current);
      revealTimerRef.current = null;
    }
  }

  async function copyAll() {
    const text = viewMode === "split" ? `${transcript}\n\n${translation}` : translation;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      alert("Copy failed.");
    }
  }

  function updateUserScrollState() {
    const panel = contentPanelRef.current;
    if (!panel) return;

    const nearBottom =
      panel.scrollHeight - panel.scrollTop - panel.clientHeight < 80;

    setAutoScroll(nearBottom);
  }

  function handlePanelScroll() {
    // Programmatic scrollTo() also fires scroll events.
    // Ignore those so "Jump to live" never flashes during new subtitles.
    if (!userScrollRef.current) return;
    updateUserScrollState();
  }

  function handleUserWheel(event: React.WheelEvent<HTMLDivElement>) {
    userScrollRef.current = true;

    if (event.deltaY < 0) {
      setAutoScroll(false);
    } else {
      window.requestAnimationFrame(updateUserScrollState);
    }

    window.setTimeout(() => {
      userScrollRef.current = false;
    }, 120);
  }

  function handleUserTouchStart() {
    userScrollRef.current = true;
  }

  function handleUserTouchEnd() {
    updateUserScrollState();
    window.setTimeout(() => {
      userScrollRef.current = false;
    }, 120);
  }

  function jumpToLive() {
    const panel = contentPanelRef.current;
    if (!panel) return;
    panel.scrollTop = panel.scrollHeight;
    setAutoScroll(true);
  }

  const detectedSource =
    sourceLanguage ||
    (languageMode === "fi-en" ? "fi" : languageMode === "en-fi" ? "en" : "fi");

  const detectedTarget =
    targetLanguage ||
    (languageMode === "fi-en" ? "en" : languageMode === "en-fi" ? "fi" : detectedSource === "fi" ? "en" : "fi");

  const leftParts = useMemo(() => splitOldAndCurrent(transcript, 3), [transcript]);
  const rightParts = useMemo(() => splitOldAndCurrent(translation, 3), [translation]);

  // Only show words that are not already present in committed text.
  const statusText = isRecording
    ? sttConnected && translatorConnected
      ? "LIVE"
      : "CONNECTING"
    : "STANDBY";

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
            <button className="start-button" onClick={startRecording}>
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
            disabled={isSwitchingEngine}
            onClick={() => switchEngine("gpt")}
          >
            GPT
          </button>

          <button
            className={engine === "qwen" ? "active" : ""}
            disabled={isSwitchingEngine}
            onClick={() => switchEngine("qwen")}
          >
            Qwen
          </button>

          <button
            className={engine === "helsinki" ? "active" : ""}
            disabled={isSwitchingEngine}
            onClick={() => switchEngine("helsinki")}
          >
            Helsinki-NLP
          </button>
        </div>
      </section>

      <section className="control-strip">
        <div className="direction-selector">
          <button className={languageMode === "auto" ? "active" : ""} onClick={() => switchLanguageMode("auto")}>
            AUTO FI ⇆ EN
          </button>
          <button className={languageMode === "fi-en" ? "active" : ""} disabled={isSwitchingMode} onClick={() => switchLanguageMode("fi-en")}>
            FI → EN
          </button>
          <button className={languageMode === "en-fi" ? "active" : ""} disabled={isSwitchingMode} onClick={() => switchLanguageMode("en-fi")}>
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
        {viewMode === "split" ? (
          <>
            <div className="split-labels">
              <div><span className="language-dot" />{languageName(detectedSource)}</div>
              <div><span className="language-dot" />{languageName(detectedTarget)}</div>
            </div>

            <div className="split-content">
              <article className="language-column">
                <div className="reading-text">
                  {leftParts.oldText && <span className="old-copy">{leftParts.oldText} </span>}
                  <span className="active-copy">
                    {leftParts.currentText || "Waiting for speech…"}
                  </span>
                </div>
              </article>

              <article className="language-column">
                <div className="reading-text">
                  {rightParts.oldText && <span className="old-copy">{rightParts.oldText} </span>}
                  <span className="active-copy">
                    {rightParts.currentText || "Translation will appear here…"}
                  </span>
                </div>
              </article>
            </div>
          </>
        ) : (
          <div className="single-content">
            <div className="single-language-label">{languageName(detectedTarget)}</div>
            <div className="single-reading">
              {rightParts.oldText && <span className="old-copy">{rightParts.oldText} </span>}
              <span className="active-copy">
                {rightParts.currentText || "Translation will appear here…"}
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
        <span>Engine: {engine === "gpt" ? "GPT" : engine === "qwen" ? "Qwen" : "Helsinki-NLP"}</span>
      </footer>
    </main>
  );
}
