import { MicIcon, TrashIcon } from "./Icons";

export default function Controls({
  isRecording,
  onPermitAudio,
  onToggleRecording,
  onClearAll,
}) {
  return (
    <div className="controls">
      <button className="btn btn-primary" onClick={onPermitAudio}>
        <MicIcon />
        Permit Audio
      </button>

      <button
        className={`btn ${isRecording ? "btn-stop" : "btn-start"}`}
        onClick={onToggleRecording}
      >
        <MicIcon />
        {isRecording ? "Stop" : "Start"}
      </button>

      <button className="btn btn-muted" onClick={onClearAll}>
        <TrashIcon />
        Clear
      </button>
    </div>
  );
}