// Corrections use row positions in a completed result. Keep the decoder text
// intact so each correction can be undone without running transcription again.
export function transcriptEditor(redraw, formatTime) {
  const el = (id) => document.getElementById(id);
  const panel = el("transcript-editor"), select = el("edit-segment"), input = el("edit-words");
  const status = el("edit-status");
  let source = [], changes = new Map(), persist = null, revision = 0;

  function label(index) {
    const row = source[index];
    const time = Number.isFinite(row.start_sec) ? " · " + formatTime(row.start_sec) : "";
    return (index + 1) + time + " · " + String(changes.get(index) ?? row.text).slice(0, 64);
  }

  function selectRow() {
    const index = Number(select.value);
    if (!source[index]) return;
    input.value = changes.get(index) ?? source[index].text;
    el("edit-undo").disabled = !changes.has(index);
    status.textContent = "";
  }

  // Long transcripts already have a rendered row per segment. Only build the
  // additional navigation options when somebody opens the editor.
  panel.addEventListener("toggle", () => {
    if (!panel.open || select.children.length || !source.length) return;
    for (let index = 0; index < source.length; index++) {
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent = label(index);
      select.appendChild(option);
    }
    select.value = "0";
    selectRow();
  });

  async function apply(undo) {
    const index = Number(select.value), row = source[index];
    if (!row) return;
    const text = undo ? row.text : input.value.trim();
    if (!text.trim()) {
      status.textContent = "Enter transcript text for this segment.";
      return;
    }
    const before = changes.get(index) ?? null;
    const replacement = text === row.text ? null : text;
    if (before === replacement) return;
    if (replacement === null) changes.delete(index);
    else changes.set(index, replacement);
    if (select.children[index]) select.children[index].textContent = label(index);
    selectRow();
    redraw([...changes]);
    status.textContent = "Updated the transcript and downloads.";
    const attempt = ++revision;
    if (!persist) return;
    try {
      const result = await persist(index, before, replacement);
      if (revision !== attempt) return;
      if (result === "changed") status.textContent = "This segment changed in another tab. Reopen the saved transcript to review it. Your edit is available in this tab.";
      else if (result !== "saved") status.textContent = "Edited in this tab. The saved transcript is unavailable.";
    } catch {
      if (revision === attempt) status.textContent = "Edited in this tab. Download the transcript to keep your correction.";
    }
  }

  select.addEventListener("change", selectRow);
  el("edit-apply").addEventListener("click", () => apply(false));
  el("edit-undo").addEventListener("click", () => apply(true));
  return {
    open(rows, edits = [], save = null) {
      revision++;
      source = rows ?? [];
      changes = new Map(edits);
      persist = save;
      select.textContent = "";
      input.value = "";
      panel.open = false;
      panel.hidden = !source.length;
      status.textContent = "";
    },
    rows(rows) {
      return rows !== source || !changes.size ? rows : rows.map((row, index) =>
        changes.has(index) ? { ...row, text: changes.get(index) } : row);
    },
  };
}
