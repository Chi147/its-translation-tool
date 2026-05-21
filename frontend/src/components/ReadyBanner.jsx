export default function ReadyBanner({
    controllerStatus,
    isSwitchingMode,
    isRecording,
    sttConnected,
    translatorConnected,
  }) {
    const controllerRunning = controllerStatus.startsWith("Running:");
  
    let status = "not-ready";
    let message = "System not started.";
  
    if (isSwitchingMode) {
      message = "Switching language mode...";
    } else if (!controllerRunning) {
      message = "Translation system is stopped.";
    } else if (!isRecording) {
      status = "ready";
      message = "System loaded. Press Start when ready.";
    } else if (!sttConnected || !translatorConnected) {
      message = "Connecting microphone and translation system...";
    } else {
      status = "ready";
      message = "Ready. You can start speaking now.";
    }
  
    return (
      <div className={`ready-banner ${status}`}>
        {message}
      </div>
    );
  }