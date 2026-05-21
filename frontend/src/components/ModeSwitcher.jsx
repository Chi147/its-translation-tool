export default function ModeSwitcher({
    speakerMode,
    controllerStatus,
    isSwitchingMode,
    onSwitchMode,
  }) {
    return (
      <div className="mode-switcher">
        <div className="mode-title">
          Current speaker language:{" "}
          {speakerMode === "fi-en" ? "Finnish" : "English"}
        </div>
  
        <div className="mode-buttons">
          <button
            className={speakerMode === "fi-en" ? "mode-button active" : "mode-button"}
            onClick={() => onSwitchMode("fi-en")}
            disabled={isSwitchingMode}
          >
            Finnish speaker
          </button>
  
          <button
            className={speakerMode === "en-fi" ? "mode-button active" : "mode-button"}
            onClick={() => onSwitchMode("en-fi")}
            disabled={isSwitchingMode}
          >
            English speaker
          </button>
        </div>
  
        <div className="mode-status">{controllerStatus}</div>
      </div>
    );
  }