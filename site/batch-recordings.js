// File handles stay in the tab. Only the current file is read into memory.
// Each result keeps its own review context and optional transcript writer.
export function recordingBatch(startFile, openTranscript, downloadBatch, onChange) {
  const el = id => document.getElementById(id);
  const items = [];
  const list = el("batch-list");
  let settings = null;
  let locked = false;

  const selected = () => items[Number(list.value)];
  const pending = () => items.find(item => item.status === "Queued");

  function controls(isBusy) {
    locked = isBusy;
    const item = selected();
    el("batch-open").disabled = isBusy || !item?.transcript;
    el("batch-retry").disabled = isBusy || !item?.failure || item.status === "Queued";
    el("batch-clear").disabled = isBusy;
    el("download-batch").disabled = isBusy || !items.some(item => item.transcript || item.failure);
  }

  // Streamed segment times already include the skipped leading audio. Compare
  // source positions across attempts, which may segment the same words differently.
  function furthestEnd(transcript) {
    let end = -1;
    for (const row of transcript.result.speaker_segments) {
      if (Number.isFinite(row.end_sec)) end = Math.max(end, row.end_sec);
    }
    return end;
  }

  function describe(item) {
    const index = item.index;
    list.children[index].textContent = (index + 1) + ". " + item.file.name + " · " +
      item.status + (item.failure ? " · " + item.failure : "");
  }

  function next() {
    const item = pending();
    if (!item || !settings) {
      settings = null;
      onChange();
      return;
    }
    item.status = "Processing";
    describe(item);
    list.value = String(item.index);
    return startFile(item.file, settings, item);
  }

  list.addEventListener("change", () => controls(locked));
  el("batch-open").addEventListener("click", () => {
    if (!locked && selected()?.transcript) openTranscript(selected());
  });
  el("batch-retry").addEventListener("click", () => {
    const item = selected();
    if (locked || !item?.failure || item.status === "Queued") return;
    item.status = "Queued";
    describe(item);
    onChange();
  });
  el("download-batch").addEventListener("click", () => {
    if (!locked) downloadBatch(items);
  });
  el("batch-clear").addEventListener("click", () => {
    if (locked) return;
    items.length = 0;
    list.textContent = "";
    el("batch-panel").hidden = true;
    onChange();
  });

  return {
    get active() { return settings !== null; },
    get count() { return items.length; },
    get hasPending() { return !!pending(); },
    controls,
    add(files) {
      for (const file of files) {
        const item = { file, index: items.length, status: "Queued", failure: "", transcript: null };
        const option = document.createElement("option");
        option.value = String(items.length);
        items.push(item);
        list.appendChild(option);
        describe(item);
      }
      if (!list.value) list.value = "0";
      el("batch-panel").hidden = false;
      onChange();
    },
    start(options) {
      if (settings || locked) return;
      settings = options;
      return next();
    },
    finish(item, transcript, failure = "", pause = false) {
      const previous = item.transcript;
      const retainPrevious = failure && previous && (!transcript || previous.context.complete ||
        furthestEnd(previous) >= furthestEnd(transcript));
      if (transcript && !retainPrevious) item.transcript = transcript;
      item.failure = failure;
      item.status = failure ? (item.transcript ? "Incomplete" : "Interrupted") : "Complete";
      describe(item);
      if (pause) settings = null;
      if (retainPrevious && (!settings || !pending())) openTranscript(item);
      return next();
    },
  };
}
