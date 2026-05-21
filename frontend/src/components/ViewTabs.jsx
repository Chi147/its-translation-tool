export default function ViewTabs({ activeView, onChangeView }) {
    return (
      <div className="view-tabs">
        <button
          className={`view-tab ${activeView === "live" ? "active" : ""}`}
          onClick={() => onChangeView("live")}
        >
          Live View
        </button>
  
        <button
          className={`view-tab ${activeView === "debug" ? "active" : ""}`}
          onClick={() => onChangeView("debug")}
        >
          Debug View
        </button>
      </div>
    );
  }