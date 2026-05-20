import { useEffect, useState, useRef } from "react";
import "./App.css";
import logoBlue from "./logo-blue.png";
import logoBlack from "./logo-black.png";

const DATA_URL = "ws://127.0.0.1:8888";
const TRANSLATION_URL = "ws://127.0.0.1:8899";

function MicIcon() {
  return (
    <svg viewBox="0 0 24 24" className="icon">
      <path d="M12 14a3 3 0 0 0 3-3V6a3 3 0 0 0-6 0v5a3 3 0 0 0 3 3Z" />
      <path d="M19 11a7 7 0 0 1-14 0" />
      <path d="M12 18v4" />
      <path d="M8 22h8" />
    </svg>
  );
}

function TrashIcon() {
  return (
    <svg viewBox="0 0 24 24" className="icon">
      <path d="M3 6h18" />
      <path d="M8 6V4h8v2" />
      <path d="M6 6l1 16h10l1-16" />
      <path d="M10 11v6" />
      <path d="M14 11v6" />
    </svg>
  );
}

function CopyIcon() {
  return (
    <svg viewBox="0 0 24 24" className="panel-icon">
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <rect x="4" y="4" width="11" height="11" rx="2" />
    </svg>
  );
}

function FileIcon() {
  return (
    <svg viewBox="0 0 24 24" className="badge-icon">
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
      <path d="M14 2v6h6" />
      <path d="M8 13h8" />
      <path d="M8 17h6" />
    </svg>
  );
}

function TranslateIcon() {
  return (
    <svg viewBox="0 0 24 24" className="badge-icon">
      <path d="M5 5h9" />
      <path d="M9 3v2" />
      <path d="M7 10c2.5-.8 4.2-2.5 5-5" />
      <path d="M6 5c.8 2.5 2.5 4.2 5 5" />
      <path d="M14 21l4-9 4 9" />
      <path d="M15.5 18h5" />
    </svg>
  );
}

function formatTime(seconds) {
  const hrs = String(Math.floor(seconds / 3600)).padStart(2, "0");
  const mins = String(Math.floor((seconds % 3600) / 60)).padStart(2, "0");
  const secs = String(seconds % 60).padStart(2, "0");
  return `${hrs}:${mins}:${secs}`;
}

export default function App() {
  const [isRecording, setIsRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [transcript, setTranscript] = useState("");
  const [translation, setTranslation] = useState("");

  const dataSocketRef = useRef(null);
  const translationSocketRef = useRef(null);
  const audioContextRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const mediaProcessorRef = useRef(null);
  const finalTranscriptRef = useRef("");
  const latestTranslationRef = useRef("");

  const [activeView, setActiveView] = useState("live");
  const [realtimeText, setRealtimeText] = useState("");
  const [finalSentences, setFinalSentences] = useState([]);
  const [latestTranslation, setLatestTranslation] = useState("");
  const [translationHistory, setTranslationHistory] = useState([]);

  const [translationMeta, setTranslationMeta] = useState({
    sourceLanguage: "",
    targetLanguage: "",
    direction: "",
  });

  useEffect(() => {
    if (!isRecording) return;

    const interval = setInterval(() => {
      setSeconds((prev) => prev + 1);
    }, 1000);

    return () => clearInterval(interval);
  }, [isRecording]);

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
        reject(error);
      };

      socket.onclose = () => {
        console.log("Disconnected from STT backend.");
      };
    });
  };


  const addTranslation = (text) => {
    const cleanText = text?.trim();
  
    if (!cleanText) return;
  
    // Avoid repeating the same translation if backend sends duplicates
    if (cleanText === latestTranslationRef.current) return;
  
    const previousTranslation = latestTranslationRef.current;
  
    if (previousTranslation) {
      setTranslationHistory((prev) =>
        [previousTranslation, ...prev].slice(0, 12)
      );
    }
  
    latestTranslationRef.current = cleanText;
    // setLatestTranslation(cleanText);
  
    // This is for Debug View / full copied text
    setTranslation((prev) => `${prev}${cleanText} `);
  };

  const connectToTranslationSocket = () => {
    return new Promise((resolve, reject) => {
      const socket = new WebSocket(TRANSLATION_URL);
      translationSocketRef.current = socket;

      socket.onopen = () => {
        console.log("Connected to translation backend.");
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
            setLatestTranslation(message.clear ? "" : message.text || "");
          }
        } catch {
          // Fallback if backend sends plain text instead of JSON
          addTranslation(event.data);
        }
      };

      socket.onerror = (error) => {
        console.error("Translation WebSocket error:", error);
        reject(error);
      };

      socket.onclose = () => {
        console.log("Disconnected from translation backend.");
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

      setTranslationMeta({
        sourceLanguage: "",
        targetLanguage: "",
        direction: "",
      });
  
      finalTranscriptRef.current = "";
      latestTranslationRef.current = "";
  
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
      stopRecording();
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
    setTranslationMeta({
      sourceLanguage: "",
      targetLanguage: "",
      direction: "",
    });

    finalTranscriptRef.current = "";
    latestTranslationRef.current = "";
  };

  const copyText = async (text) => {
    if (!text) return;

    try {
      await navigator.clipboard.writeText(text);
    } catch {
      alert("Copy failed.");
    }
  };

  return (
    <main className="app">
      <a className="brand-logo" href="/" aria-label="RoboAI home">
        <img src={logoBlue} alt="RoboAI logo" />
      </a>

      <section className="hero">
        <h1>Live Speech Translation</h1>

        <div className={`timer-pill ${isRecording ? "active" : ""}`}>
          <span className="timer-bear">
            <img src={logoBlack} alt="" />
          </span>
          <span>Timer:</span>
          <strong>{formatTime(seconds)}</strong>
        </div>

        <div className="controls">
          <button className="btn btn-primary" onClick={permitAudio}>
            <MicIcon />
            Permit Audio
          </button>

          <button
            className={`btn ${isRecording ? "btn-stop" : "btn-start"}`}
            onClick={toggleRecording}
          >
            <MicIcon />
            {isRecording ? "Stop" : "Start"}
          </button>

          <button className="btn btn-muted" onClick={clearAll}>
            <TrashIcon />
            Clear
          </button>
        </div>

        <div className="view-tabs">
          <button
            className={`view-tab ${activeView === "live" ? "active" : ""}`}
            onClick={() => setActiveView("live")}
          >
            Live View
          </button>

          <button
            className={`view-tab ${activeView === "debug" ? "active" : ""}`}
            onClick={() => setActiveView("debug")}
          >
            Debug View
          </button>
        </div>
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
                onClick={() =>
                  copyText([latestTranslation, ...translationHistory].join(" "))
                }
                aria-label="Copy translation"
              >
                <CopyIcon />
              </button>
            </div>

            <div className="subtitle-layout">
              <div className="live-block">
                <p className="section-label">Latest Translation</p>

                <div className="latest-translation-card">
                  {latestTranslation || (
                    <span className="placeholder">
                    </span>
                  )}
                </div>
              </div>

              <div className="history-block">
                <p className="section-label">Previous Translations</p>

                <div className="sentence-list">
                  {translationHistory.length > 0 ? (
                    translationHistory.map((sentence, index) => (
                      <div
                        className="sentence-item translation-item"
                        key={`${sentence}-${index}`}
                      >
                        {sentence}
                      </div>
                    ))
                  ) : (
                    <span className="placeholder">
                      Older translations will appear here...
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