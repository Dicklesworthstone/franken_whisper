// Transcript storage is separate from the model cache. Callers submit text
// windows or a final transcript, never input files or model weights.
let opening;
function database() {
  if (!opening) {
    opening = new Promise((resolve, reject) => {
      const request = indexedDB.open("franken-whisper-transcripts", 1);
      request.onupgradeneeded = () => {
        request.result.createObjectStore("runs", { keyPath: "id" });
        request.result.createObjectStore("windows");
      };
      request.onerror = () => reject(request.error);
      request.onsuccess = () => {
        const db = request.result;
        db.onversionchange = () => { db.close(); opening = null; };
        resolve(db);
      };
    }).catch(error => { opening = null; throw error; });
  }
  return opening;
}

function done(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = resolve;
    transaction.onabort = () => reject(transaction.error ?? new Error("Storage transaction aborted"));
  });
}

function allWindows(id) {
  return IDBKeyRange.bound([id, -1], [id, Number.MAX_SAFE_INTEGER]);
}

// Store each new window once. The final result replaces the entire prefix in
// one transaction, so a failed or interrupted write leaves the prefix readable.
export function transcriptWriter(kind, notify) {
  let id, started, nextWindow = 0, exists = false, failedWindow = false;
  let queue = Promise.resolve();
  function save(meta, data, final, replacePrefix = false) {
    queue = queue.then(async () => {
      if (!final && !replacePrefix && failedWindow) return;
      id ??= crypto.randomUUID();
      started ??= Date.now();
      const db = await database();
      const tx = db.transaction(["runs", "windows"], "readwrite");
      const runs = tx.objectStore("runs"), windows = tx.objectStore("windows");
      let written = false;
      const put = () => {
        runs.put({ id, kind, started, ...meta });
        if (final || replacePrefix) windows.delete(allWindows(id));
        windows.put(data, [id, final ? -1 : nextWindow]);
        written = true;
      };
      const committed = done(tx);
      if (!exists) {
        try { put(); } catch { tx.abort(); }
      } else {
        // Removing a run from another tab also stops subsequent checkpoints.
        const lookup = runs.getKey(id);
        lookup.onsuccess = () => { if (lookup.result !== undefined) put(); };
      }
      await committed;
      if (written) {
        if (replacePrefix) failedWindow = false;
        if (!exists || final) notify(meta.context.fileName, final ? "saved" : "checkpoint");
        exists = true;
        nextWindow++;
      }
    }).catch(() => {
      // Do not create a discontinuous transcript after a failed window.
      // A later authoritative result can still replace the saved prefix.
      failedWindow = true;
      notify(meta.context.fileName, "error");
    });
    return queue;
  }
  return {
    append(meta, segments) { return save(meta, segments, false); },
    replacePrefix(meta, segments) { return save(meta, segments, false, true); },
    finish(meta, result) { return save(meta, result, true); },
    editText(index, previous, text) {
      const task = queue.then(() => exists ? editSavedText(id, index, previous, text) : "missing");
      queue = task.catch(() => {});
      return task;
    },
    rename(label, name) {
      const task = queue.then(() => exists && renameSavedSpeaker(id, label, name));
      queue = task.catch(() => {});
      return task;
    },
  };
}

// Merge one edited label without rewriting model output or reviving a removed
// run. Edits to different speakers in two tabs survive either commit order.
export async function renameSavedSpeaker(id, label, name) {
  const tx = (await database()).transaction("runs", "readwrite");
  const runs = tx.objectStore("runs"), lookup = runs.get(id);
  let updated = false;
  lookup.onsuccess = () => {
    const row = lookup.result;
    if (!row?.context.complete) return;
    const edits = new Map(row.context.speakerEdits);
    edits.set(label, name);
    row.context.speakerEdits = [...edits];
    runs.put(row);
    updated = true;
  };
  await done(tx);
  return updated;
}

// Apply a single correction in the metadata transaction. Changes to other
// rows survive concurrent edits, and a removed run stays removed.
export async function editSavedText(id, index, previous, text) {
  const tx = (await database()).transaction("runs", "readwrite");
  const runs = tx.objectStore("runs"), lookup = runs.get(id);
  let outcome = "missing";
  lookup.onsuccess = () => {
    const row = lookup.result;
    if (!row?.context.complete) return;
    const edits = new Map(row.context.textEdits);
    const current = edits.get(index) ?? null;
    if (current !== previous && current !== text) {
      outcome = "changed";
      return;
    }
    if (text === null) edits.delete(index);
    else edits.set(index, text);
    row.context.textEdits = [...edits];
    runs.put(row);
    outcome = "saved";
  };
  await done(tx);
  return outcome;
}

async function list(kind) {
  const tx = (await database()).transaction("runs");
  const rows = tx.objectStore("runs").getAll();
  await done(tx);
  return rows.result.filter(r => r.kind === kind).sort((a, b) => b.started - a.started);
}

async function read(id) {
  const tx = (await database()).transaction(["runs", "windows"]);
  const run = tx.objectStore("runs").get(id);
  const chunks = tx.objectStore("windows").getAll(allWindows(id));
  await done(tx);
  if (!run.result || !chunks.result.length) throw new Error("This saved transcript is no longer available.");
  const first = chunks.result[0];
  return Array.isArray(first)
    ? { ...run.result, segments: chunks.result.flat() }
    : { ...run.result, result: first };
}

async function remove(id) {
  const tx = (await database()).transaction(["runs", "windows"], "readwrite");
  tx.objectStore("runs").delete(id);
  tx.objectStore("windows").delete(allWindows(id));
  await done(tx);
}

export function savedTranscriptControls(kind, canRestore, restore) {
  const el = id => document.getElementById(id);
  const status = el("saved-status"), picker = el("saved-list"), panel = el("saved-panel");
  let listing = 0, action = 0;
  async function refresh() {
    const generation = ++listing;
    const rows = await list(kind);
    if (generation !== listing) return;
    const selected = picker.value;
    picker.textContent = "";
    for (const row of rows) {
      const option = document.createElement("option");
      option.value = row.id;
      option.textContent = row.context.fileName + " · " + (row.context.complete ? "complete" : "incomplete") +
        (row.context.task === "translate" ? " · English translation" : "") +
        " · " + new Date(row.started).toLocaleString();
      picker.appendChild(option);
    }
    if (rows.some(r => r.id === selected)) picker.value = selected;
    panel.hidden = !rows.length;
    if (!rows.length) status.textContent = "No saved transcripts for this transcriber.";
  }
  const showError = error => { status.textContent = "Could not access saved transcripts. " + error.message; };
  el("saved-browse").addEventListener("click", () => refresh().catch(showError));
  el("saved-open").addEventListener("click", async () => {
    const generation = ++action, id = picker.value;
    if (!id || !canRestore()) return;
    try {
      const row = await read(id);
      if (generation === action && picker.value === id && canRestore()) {
        restore(row);
        status.textContent = "Opened " + row.context.fileName + ".";
      }
    } catch (error) { showError(error); }
  });
  el("saved-remove").addEventListener("click", async () => {
    const id = picker.value;
    if (!id) return;
    action++;
    try {
      await remove(id);
      status.textContent = "Removed the saved transcript from this device.";
      await refresh();
    } catch (error) { showError(error); }
  });
  return {
    begin() {
      action++; // Retire an outstanding restore when a new run starts.
      if (!el("keep-transcript").checked) return null;
      return transcriptWriter(kind, (name, event) => {
        status.textContent = event === "error" ? "Could not save " + name + ". Download the transcript to keep a copy." :
          event === "saved" ? "Saved " + name + " on this device." :
          "Saving decoded text for " + name + " on this device.";
        if (!panel.hidden) void refresh().catch(showError);
      });
    },
  };
}
