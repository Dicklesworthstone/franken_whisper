function timestamp(milliseconds, separator) {
  const hours = Math.floor(milliseconds / 3600000);
  const minutes = Math.floor(milliseconds / 60000) % 60;
  const seconds = Math.floor(milliseconds / 1000) % 60;
  return [hours, minutes, seconds].map((part) => String(part).padStart(2, "0")).join(":") +
    separator + String(milliseconds % 1000).padStart(3, "0");
}

// Also used when reopening older saved transcripts that contain only a count.
export function transcriptGapNotice(result) {
  const count = result.dropped_windows;
  if (!Number.isInteger(count) || count <= 0) return "";
  const summary = count + " window(s) dropped without output.";
  const ranges = (result.dropped_window_details ?? []).filter(gap =>
    Number.isFinite(gap?.start_sec) && Number.isFinite(gap.end_sec) && gap.end_sec > gap.start_sec
  ).map(gap => timestamp(Math.round(gap.start_sec * 1000), ".") + "–" +
    timestamp(Math.round(gap.end_sec * 1000), "."));
  return ranges.length ? summary + " Review " + ranges.join(", ") + "." : summary;
}

// Captions are plain text. Collapsing whitespace prevents a blank line in
// a transcript or speaker name from ending a cue and introducing a new one.
function cueText(text) {
  return String(text ?? "").replace(/\s+/gu, " ").trim()
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

export function captionFile(segments, format, speakerName) {
  const webvtt = format === "vtt";
  const separator = webvtt ? "." : ",";
  const cues = [];
  for (const segment of segments) {
    const { start_sec: start, end_sec: end } = segment;
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) continue;
    const text = cueText(segment.text);
    if (!text) continue;
    const from = Math.round(start * 1000);
    const to = Math.max(from + 1, Math.round(end * 1000));
    const name = cueText(segment.speaker == null ? "" : speakerName?.(segment.speaker));
    cues.push({ from, to, text: name ? name + ": " + text : text });
  }
  cues.sort((a, b) => a.from - b.from);
  const blocks = cues.map(({ from, to, text }, i) =>
    `${i + 1}\n${timestamp(from, separator)} --> ${timestamp(to, separator)}\n${text}\n\n`
  );
  return (webvtt ? "WEBVTT\n\n" : "") + blocks.join("");
}
