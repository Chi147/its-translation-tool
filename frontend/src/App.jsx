import { useEffect, useState, useRef } from "react";
import "./App.css";
import logoBlue from "./logo-blue.png";
import logoBlack from "./logo-black.png";
import { DATA_URL, TRANSLATION_URL, CONTROLLER_URL } from "./constants/urls";
import { formatTime } from "./utils/formatTime";
import {
  MicIcon,
  TrashIcon,
  CopyIcon,
  FileIcon,
  TranslateIcon,
} from "./components/Icons";
import Controls from "./components/Controls";
import ModeSwitcher from "./components/ModeSwitcher";
import ReadyBanner from "./components/ReadyBanner";
import ViewTabs from "./components/ViewTabs";


export default function App() {
  const [isRecording, setIsRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [transcript, setTranscript] = useState("");
  const [translation, setTranslation] = useState("");
  const [translatorConnected, setTranslatorConnected] = useState(false);
  const [sttConnected, setSttConnected] = useState(false);

  const dataSocketRef = useRef(null);
  const translationSocketRef = useRef(null);
  const audioContextRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const mediaProcessorRef = useRef(null);
  const finalTranscriptRef = useRef("");
  const latestTranslationRef = useRef("");
  const latestSubtitleRef = useRef("");
  const recentSubtitleChunksRef = useRef([]);
  const recentTranslationTextsRef = useRef([]);
  const translationParagraphRef = useRef(null);
  const translationRevealQueueRef = useRef([]);
  const translationRevealTimerRef = useRef(null);

  const [activeView, setActiveView] = useState("live");
  const [realtimeText, setRealtimeText] = useState("");
  const [finalSentences, setFinalSentences] = useState([]);
  const [latestTranslation, setLatestTranslation] = useState("");
  const [translationHistory, setTranslationHistory] = useState([]);
  const [translationChunks, setTranslationChunks] = useState([]);
  const [latestTranslationChunkId, setLatestTranslationChunkId] = useState(null);

  const [translationMeta, setTranslationMeta] = useState({
    sourceLanguage: "",
    targetLanguage: "",
    direction: "",
  });

  const [speakerMode, setSpeakerMode] = useState("fi-en");
  const [controllerStatus, setControllerStatus] = useState("Checking controller...");
  const [isSwitchingMode, setIsSwitchingMode] = useState(false);

  async function fetchControllerStatus() {
    try {
      const response = await fetch(`${CONTROLLER_URL}/status`);
      const data = await response.json();
  
      if (data.running) {
        setSpeakerMode(data.mode);
        setControllerStatus(`Running: ${data.label}`);
      } else {
        setControllerStatus("Stopped");
      }
    } catch (error) {
      setControllerStatus("Controller not reachable");
      console.error("Controller status error:", error);
    }
  }
  
  async function switchSpeakerMode(mode) {
    setIsSwitchingMode(true);
    setControllerStatus("Switching mode...");
  
    try {
      const response = await fetch(`${CONTROLLER_URL}/switch-mode`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ mode }),
      });
  
      const data = await response.json();
  
      if (data.error) {
        setControllerStatus(`Error: ${data.error}`);
        console.error("Switch mode error:", data);
        return;
      }
  
      setSpeakerMode(data.mode);
      setControllerStatus(`Running: ${data.label}`);
    } catch (error) {
      setControllerStatus("Failed to switch mode");
      console.error("Switch mode request failed:", error);
    } finally {
      setIsSwitchingMode(false);
    }
  }

  useEffect(() => {
    fetchControllerStatus();
  }, []);

  const REVEAL_WORD_GROUP_SIZE = 4;
  const MIN_REVEAL_DELAY_MS = 420;
  const MAX_REVEAL_DELAY_MS = 950;

  const clearTranslationRevealQueue = () => {
    if (translationRevealTimerRef.current) {
      clearTimeout(translationRevealTimerRef.current);
      translationRevealTimerRef.current = null;
    }

    translationRevealQueueRef.current = [];
  };

  useEffect(() => {
    return () => {
      clearTranslationRevealQueue();
    };
  }, []);

  useEffect(() => {
    if (!isRecording) return;

    const interval = setInterval(() => {
      setSeconds((prev) => prev + 1);
    }, 1000);

    return () => clearInterval(interval);
  }, [isRecording]);

  useEffect(() => {
    if (translationParagraphRef.current) {
      translationParagraphRef.current.scrollTop =
        translationParagraphRef.current.scrollHeight;
    }
  }, [translationChunks]);

  const permitAudio = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      stream.getTracks().forEach((track) => track.stop());
      alert("Microphone permission granted.");
    } catch {
      alert("Microphone permission was denied.");
    }
  };

  const connectToDataSocket = () => {
    return new Promise((resolve, reject) => {
      const socket = new WebSocket(DATA_URL);
      dataSocketRef.current = socket;

      socket.onopen = () => {
        console.log("Connected to STT backend.");
        setSttConnected(true);
        resolve(socket);
      };

      socket.onmessage = (event) => {
        try {
          const message = JSON.parse(event.data);

          if (message.type === "realtime") {
            setRealtimeText(message.text);
            setTranscript(message.text);
          }

          if (message.type === "fullSentence") {
            finalTranscriptRef.current += message.text + " ";

            setFinalSentences((prev) => [...prev, message.text]);
            setTranscript(finalTranscriptRef.current);
            setRealtimeText("");
          }
        } catch (error) {
          console.error("Error parsing backend message:", error);
        }
      };

      socket.onerror = (error) => {
        console.error("WebSocket error:", error);
        setSttConnected(false);
        reject(error);
      };

      socket.onclose = () => {
        console.log("Disconnected from STT backend.");
        setSttConnected(false);
      };
    });
  };


  const normalizeText = (text = "") =>
    text
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]/gu, " ")
      .replace(/\s+/g, " ")
      .trim();

  const hasSimilarMeaning = (newText, oldText) => {
    const a = normalizeText(newText);
    const b = normalizeText(oldText);

    if (!a || !b) return false;
    if (a === b) return true;

    // One text is mostly contained in the other.
    // This catches repeated chunks with small punctuation/wording changes.
    if (a.includes(b) && b.length >= 25 && b.length / a.length >= 0.85) {
      return true;
    }

    if (b.includes(a) && a.length >= 25 && a.length / b.length >= 0.85) {
      return true;
    }

    const aWords = a.split(" ");
    const bWords = b.split(" ");
    const minWords = Math.min(aWords.length, bWords.length);

    let samePrefixWords = 0;

    while (
      samePrefixWords < minWords &&
      aWords[samePrefixWords] === bWords[samePrefixWords]
    ) {
      samePrefixWords += 1;
    }

    const lengthRatio =
      Math.min(a.length, b.length) / Math.max(a.length, b.length);

    if (
      samePrefixWords >= 5 &&
      samePrefixWords / minWords >= 0.8 &&
      lengthRatio >= 0.75
    ) {
      return true;
    }

    return false;
  };

  const isDuplicateInRecent = (text, recentItems) =>
    recentItems.some((item) => hasSimilarMeaning(text, item));

  const rememberRecent = (ref, text, limit = 12) => {
    const normalizedText = normalizeText(text);

    ref.current = [
      text,
      ...ref.current.filter((item) => normalizeText(item) !== normalizedText),
    ].slice(0, limit);
  };

  const endsSentence = (text = "") => /[.!?]\s*$/.test(text.trim());

  const splitIntoSentencePieces = (text = "") => {
    const matches = text.match(/[^.!?]+[.!?]+|[^.!?]+$/g);

    return (matches || [])
      .map((part) => part.trim())
      .filter(Boolean);
  };

  const splitIntoReadablePieces = (text = "") => {
    const sentencePieces = splitIntoSentencePieces(text);
    const readablePieces = [];

    for (const sentencePiece of sentencePieces) {
      const words = sentencePiece.split(/\s+/).filter(Boolean);

      if (words.length <= REVEAL_WORD_GROUP_SIZE + 1) {
        readablePieces.push(sentencePiece);
        continue;
      }

      for (let i = 0; i < words.length; i += REVEAL_WORD_GROUP_SIZE) {
        readablePieces.push(words.slice(i, i + REVEAL_WORD_GROUP_SIZE).join(" "));
      }
    }

    return readablePieces;
  };

  const capitalizeFirstAlpha = (text = "") =>
    text.replace(/^(\s*)([a-z])/, (_, spaces, letter) => {
      return `${spaces}${letter.toUpperCase()}`;
    });

  const capitalizeAfterSentenceBreaks = (text = "") =>
    text.replace(/([.!?]\s+)([a-z])/g, (_, prefix, letter) => {
      return `${prefix}${letter.toUpperCase()}`;
    });

  const formatDisplayChunk = (text = "", previousText = "") => {
    let formatted = capitalizeAfterSentenceBreaks(text.trim());

    if (!previousText || endsSentence(previousText)) {
      formatted = capitalizeFirstAlpha(formatted);
    }

    return formatted;
  };

  const appendTranslationChunk = (text) => {
    const cleanText = text?.trim();

    if (!cleanText) return;

    const pieces = splitIntoSentencePieces(cleanText);
    const now = Date.now();

    setTranslationChunks((prev) => {
      const next = [...prev];

      let sentenceId = 0;

      if (next.length > 0) {
        const lastChunk = next[next.length - 1];
        sentenceId = lastChunk.sentenceId;

        if (endsSentence(lastChunk.text)) {
          sentenceId += 1;
        }
      }

      let newestId = null;

      for (const piece of pieces) {
        const previousText = next.length > 0 ? next[next.length - 1].text : "";
        const formattedPiece = formatDisplayChunk(piece, previousText);

        if (!formattedPiece) continue;

        const id = `${now}-${Math.random().toString(36).slice(2)}`;

        next.push({
          id,
          text: formattedPiece,
          sentenceId,
          createdAt: now,
        });

        newestId = id;

        if (endsSentence(formattedPiece)) {
          sentenceId += 1;
        }
      }

      if (newestId) {
        setLatestTranslationChunkId(newestId);
      }

      // Keep enough history for a paragraph, but avoid unlimited DOM growth.
      return next.slice(-180);
    });
  };

  const getRevealDelayMs = (piece = "") => {
    const wordCount = piece.split(/\s+/).filter(Boolean).length;
    const delay = wordCount * 170;

    return Math.max(MIN_REVEAL_DELAY_MS, Math.min(MAX_REVEAL_DELAY_MS, delay));
  };

  const scheduleNextQueuedTranslation = () => {
    if (translationRevealTimerRef.current) return;
    if (translationRevealQueueRef.current.length === 0) return;

    const nextPiece = translationRevealQueueRef.current.shift();

    appendTranslationChunk(nextPiece);
    setLatestTranslation(nextPiece);

    translationRevealTimerRef.current = setTimeout(() => {
      translationRevealTimerRef.current = null;
      scheduleNextQueuedTranslation();
    }, getRevealDelayMs(nextPiece));
  };

  const queueTranslationChunk = (text) => {
    const cleanText = text?.trim();

    if (!cleanText) return;

    const readablePieces = splitIntoReadablePieces(cleanText);

    if (readablePieces.length === 0) return;

    translationRevealQueueRef.current.push(...readablePieces);
    scheduleNextQueuedTranslation();
  };

  const addTranslation = (text) => {
    const cleanText = text?.trim();

    if (!cleanText) return;

    // Full translation messages are used for Previous Translations and Debug View.
    // They must NOT update the Latest Translation card, because that card is used
    // for live subtitle chunks. Mixing both is what caused repeated-looking UI.
    if (
      latestTranslationRef.current &&
      hasSimilarMeaning(cleanText, latestTranslationRef.current)
    ) {
      return;
    }

    if (isDuplicateInRecent(cleanText, recentTranslationTextsRef.current)) {
      return;
    }

    latestTranslationRef.current = cleanText;
    rememberRecent(recentTranslationTextsRef, cleanText, 12);

    queueTranslationChunk(cleanText);
    setLatestTranslation(cleanText);

    setTranslationHistory((prev) => {
      const filtered = prev.filter((item) => !hasSimilarMeaning(cleanText, item));
      return [cleanText, ...filtered].slice(0, 12);
    });

    // This is for Debug View / full copied text.
    setTranslation((prev) => `${prev}${cleanText} `);
  };

  const addSubtitle = (text) => {
    const cleanText = text?.trim();

    if (!cleanText) return;

    // Subtitle chunks used to bypass duplicate checking completely.
    if (
      latestSubtitleRef.current &&
      hasSimilarMeaning(cleanText, latestSubtitleRef.current)
    ) {
      return;
    }

    if (isDuplicateInRecent(cleanText, recentSubtitleChunksRef.current)) {
      return;
    }

    latestSubtitleRef.current = cleanText;
    rememberRecent(recentSubtitleChunksRef, cleanText, 12);

    // Keep the same UI: Latest Translation card displays live subtitle chunks.
    setLatestTranslation(cleanText);
  };

  const connectToTranslationSocket = () => {
    return new Promise((resolve, reject) => {
      const socket = new WebSocket(TRANSLATION_URL);
      translationSocketRef.current = socket;

      socket.onopen = () => {
        console.log("Connected to translation backend.");
        setTranslatorConnected(true);
        resolve(socket);
      };

      socket.onmessage = (event) => {
        try {
          const message = JSON.parse(event.data);
      
          if (message.type === "translation") {
            const translatedText =
              message.translation ||
              message.text ||
              message.en ||
              message.english ||
              "";
          
            setTranslationMeta({
              sourceLanguage: message.source_language || "",
              targetLanguage: message.target_language || "",
              direction: message.direction || "",
            });
          
            addTranslation(translatedText);
          }
      
          if (message.type === "subtitle") {
            if (message.clear) {
              // Only clear the visible subtitle.
              // Do NOT reset duplicate memory here, because the backend sends
              // clear messages between subtitle chunks.
              setLatestTranslation("");
            } else {
              addSubtitle(message.text || "");
            }
          }
        } catch {
          // Fallback if backend sends plain text instead of JSON
          addTranslation(event.data);
        }
      };

      socket.onerror = (error) => {
        console.error("Translation WebSocket error:", error);
        setTranslatorConnected(false);
        reject(error);
      };

      socket.onclose = () => {
        console.log("Disconnected from translation backend.");
        setTranslatorConnected(false);
      };
    });
  };

  const sendAudioChunk = (audioData, sampleRate) => {
    const socket = dataSocketRef.current;

    if (!socket || socket.readyState !== WebSocket.OPEN) return;

    const float32Array = new Float32Array(audioData);
    const pcm16Data = new Int16Array(float32Array.length);

    for (let i = 0; i < float32Array.length; i++) {
      pcm16Data[i] = Math.max(-1, Math.min(1, float32Array[i])) * 0x7fff;
    }

    const metadata = JSON.stringify({ sampleRate });
    const metadataLength = new Uint32Array([metadata.length]);
    const metadataBuffer = new TextEncoder().encode(metadata);

    const message = new Uint8Array(
      metadataLength.byteLength + metadataBuffer.byteLength + pcm16Data.byteLength
    );

    message.set(new Uint8Array(metadataLength.buffer), 0);
    message.set(metadataBuffer, metadataLength.byteLength);
    message.set(
      new Uint8Array(pcm16Data.buffer),
      metadataLength.byteLength + metadataBuffer.byteLength
    );

    socket.send(message);
  };

  const startRecording = async () => {
    try {
      setTranscript("");
      setTranslation("");
      setRealtimeText("");
      setFinalSentences([]);
      setLatestTranslation("");
      setTranslationHistory([]);
      clearTranslationRevealQueue();
      setTranslationChunks([]);
      setLatestTranslationChunkId(null);

      setTranslationMeta({
        sourceLanguage: "",
        targetLanguage: "",
        direction: "",
      });
  
      finalTranscriptRef.current = "";
      latestTranslationRef.current = "";
      latestSubtitleRef.current = "";
      recentSubtitleChunksRef.current = [];
      recentTranslationTextsRef.current = [];
  
      setSeconds(0);

      await connectToTranslationSocket().catch(() => {
        console.warn("Translation socket not available yet.");
      });

      await connectToDataSocket();

      const audioContext = new AudioContext();
      const mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const input = audioContext.createMediaStreamSource(mediaStream);

      const mediaProcessor = audioContext.createScriptProcessor(1024, 1, 1);

      mediaProcessor.onaudioprocess = (event) => {
        const audioData = event.inputBuffer.getChannelData(0);
        sendAudioChunk(audioData, audioContext.sampleRate);
      };

      input.connect(mediaProcessor);
      mediaProcessor.connect(audioContext.destination);

      audioContextRef.current = audioContext;
      mediaStreamRef.current = mediaStream;
      mediaProcessorRef.current = mediaProcessor;

      setIsRecording(true);
    } catch (error) {
      console.error("Error starting recording:", error);
      alert(`Could not start recording: ${error.message || error}`);
      stopRecording();
      setSttConnected(false);
      setTranslatorConnected(false);
    }
  };

  const stopRecording = () => {
    if (mediaProcessorRef.current) {
      mediaProcessorRef.current.disconnect();
      mediaProcessorRef.current = null;
    }

    if (audioContextRef.current) {
      audioContextRef.current.close();
      audioContextRef.current = null;
    }

    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }

    if (dataSocketRef.current) {
      dataSocketRef.current.close();
      dataSocketRef.current = null;
    }

    if (translationSocketRef.current) {
      translationSocketRef.current.close();
      translationSocketRef.current = null;
    }

    setIsRecording(false);
  };

  const toggleRecording = () => {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  };

  const clearAll = () => {
    stopRecording();
    setSeconds(0);

    setTranscript("");
    setTranslation("");

    setRealtimeText("");
    setFinalSentences([]);
    setLatestTranslation("");
    setTranslationHistory([]);
    clearTranslationRevealQueue();
    setTranslationChunks([]);
    setLatestTranslationChunkId(null);
    setTranslationMeta({
      sourceLanguage: "",
      targetLanguage: "",
      direction: "",
    });

    finalTranscriptRef.current = "";
    latestTranslationRef.current = "";
    latestSubtitleRef.current = "";
    recentSubtitleChunksRef.current = [];
    recentTranslationTextsRef.current = [];
  };

  const copyText = async (text) => {
    if (!text) return;

    try {
      await navigator.clipboard.writeText(text);
    } catch {
      alert("Copy failed.");
    }
  };

  const currentTranslationSentenceId =
    translationChunks.length > 0
      ? translationChunks[translationChunks.length - 1].sentenceId
      : 0;

  return (
    <main className="app">
      <a className="brand-logo" href="/" aria-label="RoboAI home">
        <img src={logoBlue} alt="RoboAI logo" />
      </a>

      <section className="hero">
        <h1>Live Speech Translation</h1>

        <ReadyBanner
          controllerStatus={controllerStatus}
          isSwitchingMode={isSwitchingMode}
          isRecording={isRecording}
          sttConnected={sttConnected}
          translatorConnected={translatorConnected}
        />

        <div className={`timer-pill ${isRecording ? "active" : ""}`}>
          <span className="timer-bear">
            <img src={logoBlack} alt="" />
          </span>
          <span>Timer:</span>
          <strong>{formatTime(seconds)}</strong>
        </div>

        <Controls
          isRecording={isRecording}
          onPermitAudio={permitAudio}
          onToggleRecording={toggleRecording}
          onClearAll={clearAll}
        />

        <ModeSwitcher
          speakerMode={speakerMode}
          controllerStatus={controllerStatus}
          isSwitchingMode={isSwitchingMode}
          onSwitchMode={switchSpeakerMode}
        />

        <ViewTabs activeView={activeView} onChangeView={setActiveView} />
      </section>

      {activeView === "live" ? (
        <section className="panels live-panels">
          <article className="panel panel-blue">
            <div className="panel-header">
              <div className="title-group">
                <span className="icon-badge">
                  <FileIcon />
                </span>
                <h2>Final Transcript</h2>
              </div>

              <button
                className="copy-btn"
                onClick={() => copyText(finalSentences.join(" "))}
                aria-label="Copy final transcript"
              >
                <CopyIcon />
              </button>
            </div>

            <div className="subtitle-layout">
              <div className="live-block">
                <p className="section-label">Listening Now</p>
                <div className="realtime-card">
                  {realtimeText || (
                    <span className="placeholder"></span>
                  )}
                </div>
              </div>

              <div className="history-block">
                <p className="section-label">Final Sentences</p>

                <div className="sentence-list">
                  {finalSentences.length > 0 ? (
                    [...finalSentences].reverse().map((sentence, index) => (
                      <div className="sentence-item" key={`${sentence}-${index}`}>
                        {sentence}
                      </div>
                    ))
                  ) : (
                    <span className="placeholder">
                      Confirmed sentences will appear here...
                    </span>
                  )}
                </div>
              </div>
            </div>
          </article>

          <article className="panel panel-teal">
            <div className="panel-header">
              <div className="title-group">
                <span className="icon-badge">
                  <TranslateIcon />
                </span>
                <h2>
                  Translated Text
                  {translationMeta.sourceLanguage && translationMeta.targetLanguage
                    ? ` (${translationMeta.sourceLanguage.toUpperCase()} → ${translationMeta.targetLanguage.toUpperCase()})`
                    : ""}
                </h2>
              </div>

              <button
                className="copy-btn"
                onClick={() => copyText(translation)}
                aria-label="Copy translation"
              >
                <CopyIcon />
              </button>
            </div>

            <div className="subtitle-layout translation-live-layout">
              <div className="live-block translation-live-block">
                <p className="section-label">Live Translation Paragraph</p>

                <div
                  className="translation-paragraph-card"
                  ref={translationParagraphRef}
                >
                  {translationChunks.length > 0 ? (
                    translationChunks.map((chunk) => {
                      const isOld = chunk.sentenceId < currentTranslationSentenceId;
                      const isLatest = chunk.id === latestTranslationChunkId;

                      let className = "translation-chunk";

                      if (isOld) {
                        className += " old-translation";
                      } else {
                        className += " current-translation";
                      }

                      if (isLatest) {
                        className += " latest-translation-chunk";
                      }

                      return (
                        <span className={className} key={chunk.id}>
                          {chunk.text + " "}
                        </span>
                      );
                    })
                  ) : (
                    <span className="placeholder">
                      Translation will build here as a paragraph...
                    </span>
                  )}
                </div>
              </div>
            </div>
          </article>
        </section>
      ) : (
        <section className="panels">
          <article className="panel panel-blue">
            <div className="panel-header">
              <div className="title-group">
                <span className="icon-badge">
                  <FileIcon />
                </span>
                <h2>Final Transcript</h2>
              </div>

              <button
                className="copy-btn"
                onClick={() => copyText(transcript)}
                aria-label="Copy transcript"
              >
                <CopyIcon />
              </button>
            </div>

            <div className="text-box">
              {transcript || (
                <span className="placeholder">Your speech will appear here...</span>
              )}
            </div>
          </article>

          <article className="panel panel-teal">
            <div className="panel-header">
              <div className="title-group">
                <span className="icon-badge">
                  <TranslateIcon />
                </span>
                <h2>
                  Translated Text
                  {translationMeta.sourceLanguage && translationMeta.targetLanguage
                    ? ` (${translationMeta.sourceLanguage.toUpperCase()} → ${translationMeta.targetLanguage.toUpperCase()})`
                    : ""}
                </h2>
              </div>

              <button
                className="copy-btn"
                onClick={() => copyText(translation)}
                aria-label="Copy translation"
              >
                <CopyIcon />
              </button>
            </div>

            <div className="text-box">
              {translation || (
                <span className="placeholder">Translation will appear here...</span>
              )}
            </div>
          </article>
        </section>
      )}
    </main>
  );
}