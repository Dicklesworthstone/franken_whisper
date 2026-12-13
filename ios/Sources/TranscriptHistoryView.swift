import Observation
import SwiftUI
import UIKit

struct TranscriptHistorySheet: View {
    @Bindable var history: TranscriptHistoryStore
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ZStack {
                LaboratoryBackground()
                ScrollView {
                    TranscriptHistoryLibrary(history: history)
                        .padding(16)
                }
                .scrollIndicators(.hidden)
            }
            .navigationTitle("Recent transcripts")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .accessibilityIdentifier("transcript-history-sheet")
    }
}

struct TranscriptHistoryLibrary: View {
    @Bindable var history: TranscriptHistoryStore
    @State private var confirmClear = false
    @State private var copiedID: UUID?
    @State private var entryToRead: TranscriptHistoryEntry?
    @State private var entryToRedact: TranscriptHistoryEntry?

    var body: some View {
        LabPanel {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    LabLabel(text: "Private library")
                    Spacer()
                    if !history.entries.isEmpty {
                        Button("Clear All", role: .destructive) { confirmClear = true }
                            .buttonStyle(GhostButtonStyle(tint: Lab.danger))
                    }
                }
                Toggle("Save new transcripts to history", isOn: $history.automaticallySavesTranscripts)
                    .tint(Lab.emerald)
                    .accessibilityHint("Turning this off removes the active run’s saved progress and stops saving new runs.")
                privacyNote
                if history.hasPendingRemoval {
                    StatusLine(kind: .warn, text: "Some removed transcript files still need to be erased from this device.")
                    Button("Retry file removal") { history.retryRemoval() }
                        .buttonStyle(GhostButtonStyle())
                }
                if history.entries.isEmpty {
                    ContentUnavailableView(
                        "No recent transcripts",
                        systemImage: "quote.bubble",
                        description: Text(history.automaticallySavesTranscripts
                            ? "Completed and recovered partial transcripts appear here after a run."
                            : "Automatic saving is off. You can still read and export the current result.")
                    )
                    .foregroundStyle(Lab.textSecondary)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 24)
                } else {
                    LazyVStack(spacing: 12) {
                        ForEach(history.entries) { entry in historyCard(entry) }
                    }
                }
            }
        }
        .alert("Clear recent transcripts?", isPresented: $confirmClear) {
            Button("Clear All", role: .destructive) { history.deleteAll() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(
                "This permanently removes every locally saved transcript. "
                    + "Your models and source recordings stay intact."
            )
        }
        .sheet(item: $entryToRedact) { entry in
            HistoryRedactionSheet(entry: entry, history: history)
        }
        .sheet(item: $entryToRead) { entry in
            if let text = history.text(for: entry) {
                TranscriptReader(title: entry.sourceName, text: text)
            }
        }
        .onChange(of: history.entries) { _, entries in
            if let entry = entryToRead, !entries.contains(where: { $0.id == entry.id }) {
                entryToRead = nil
            }
            if let entry = entryToRedact, !entries.contains(where: { $0.id == entry.id }) {
                entryToRedact = nil
            }
        }
        .accessibilityIdentifier("transcript-history-library")
    }

    private var privacyNote: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "lock.shield.fill").foregroundStyle(Lab.emerald)
            VStack(alignment: .leading, spacing: 5) {
                Text(
                    "Only the Markdown transcript and minimal run facts are saved. Source audio, "
                        + "video, model prompts, and word-level timing are never copied into history. "
                        + "During batch transcription, completed windows are saved here as a partial transcript. "
                        + "The newest 20 transcripts are kept for up to 14 days."
                )
                .font(.system(size: Lab.typeSize(11), weight: .medium))
                .foregroundStyle(Lab.textSecondary)
                Text(storageSummary)
                    .font(.system(size: Lab.typeSize(9), weight: .bold, design: .monospaced))
                    .foregroundStyle(Lab.violet)
            }
        }
        .padding(12)
        .background(Lab.panelStrong, in: RoundedRectangle(cornerRadius: 12))
        .accessibilityElement(children: .combine)
    }

    private var storageSummary: String {
        let size = ByteCountFormatter.string(fromByteCount: Int64(history.storageBytes), countStyle: .file)
        let noun = history.entries.count == 1 ? "transcript" : "transcripts"
        return "\(history.entries.count) \(noun) · \(size) on this device"
    }

    private func historyCard(_ entry: TranscriptHistoryEntry) -> some View {
        let text = history.text(for: entry)
        return VStack(alignment: .leading, spacing: 10) {
            historyHeader(entry)
            historyPreview(text)
            historyActions(entry, text: text)
            Text(entrySummary(entry))
                .font(.system(size: Lab.typeSize(9), design: .monospaced))
                .foregroundStyle(Lab.textSecondary)
        }
        .padding(12)
        .background(Lab.panelStrong, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Lab.stroke, lineWidth: 1))
        .accessibilityIdentifier("history-entry-\(entry.id.uuidString)")
    }

    private func historyHeader(_ entry: TranscriptHistoryEntry) -> some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 3) {
                Text(entry.sourceName)
                    .font(.system(size: Lab.typeSize(15), weight: .bold))
                    .foregroundStyle(Lab.textPrimary)
                    .lineLimit(1)
                Text(entry.createdAt.formatted(date: .abbreviated, time: .shortened))
                    .font(.system(size: Lab.typeSize(10), design: .monospaced))
                    .foregroundStyle(Lab.textSecondary)
            }
            Spacer()
            Text(entry.translatedToEnglish ? "EN TRANSLATION" : entry.language.uppercased())
                .font(.system(size: Lab.typeSize(9), weight: .bold, design: .monospaced))
                .foregroundStyle(Lab.cyan)
                .lineLimit(1)
        }
    }

    @ViewBuilder
    private func historyPreview(_ text: String?) -> some View {
        if let text {
            Text(verbatim: String(text.prefix(600)))
                .font(.system(size: Lab.typeSize(11), design: .monospaced))
                .foregroundStyle(Lab.textPrimary)
                .lineLimit(5)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            StatusLine(kind: .warn, text: "The saved transcript is unavailable.")
        }
    }

    @ViewBuilder private func historyActions(_ entry: TranscriptHistoryEntry, text: String?) -> some View {
        if text != nil {
            Button { entryToRead = entry } label: {
                Label("Read and find", systemImage: "doc.text.magnifyingglass")
            }
            .buttonStyle(GhostButtonStyle())
            .accessibilityLabel("Read and search transcript")
            Button {
                entryToRedact = entry
            } label: {
                Label("Redact text…", systemImage: "eraser")
            }
            .buttonStyle(GhostButtonStyle())
        }
        HStack(spacing: 8) {
            if let url = history.fileURL(for: entry) {
                ShareLink(item: url) { Label("Share", systemImage: "square.and.arrow.up") }
                    .buttonStyle(GhostButtonStyle())
            }
            Button {
                guard let text = history.text(for: entry) else { return }
                UIPasteboard.general.string = text
                copiedID = entry.id
            } label: {
                Label(copiedID == entry.id ? "Copied" : "Copy",
                      systemImage: copiedID == entry.id ? "checkmark" : "doc.on.doc")
            }
            .buttonStyle(GhostButtonStyle(tint: Lab.emerald))
            .disabled(text == nil)
            Spacer()
            Button(role: .destructive) { history.delete(entry) } label: {
                Image(systemName: "trash")
            }
            .buttonStyle(GhostButtonStyle(tint: Lab.danger))
            .accessibilityLabel("Delete \(entry.sourceName) transcript")
        }
    }

    private func entrySummary(_ entry: TranscriptHistoryEntry) -> String {
        ["\(entry.characterCount) characters",
         String(format: "%.1fs audio", entry.audioSeconds),
         String(format: "%.1fs processing", entry.processingSeconds)]
            .joined(separator: " · ")
    }
}

private struct HistoryRedactionSheet: View {
    let entry: TranscriptHistoryEntry
    let history: TranscriptHistoryStore
    @State private var phrase = ""
    @State private var errorMessage: String?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Text(entry.sourceName)
                    TextField("Exact text to redact", text: $phrase, axis: .vertical)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                        .accessibilityIdentifier("history-redaction-phrase")
                } footer: {
                    Text("Replace every case-sensitive match in this saved transcript and its source name with [redacted]. This change to the library copy is permanent.")
                }
                if let errorMessage {
                    Text(errorMessage).foregroundStyle(.red)
                }
            }
            .navigationTitle("Redact saved text")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Redact", role: .destructive) {
                        do {
                            try history.redact(phrase, in: entry)
                            dismiss()
                        } catch TranscriptHistoryError.cleanupPending {
                            // The replacement is visible; retry erasing its
                            // predecessor from the library's removal control.
                            dismiss()
                        } catch {
                            errorMessage = error.localizedDescription
                        }
                    }
                    .disabled(phrase.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
        }
    }
}

struct TranscriptReaderButton: View {
    let title: String
    let transcript: () -> String
    @State private var isReading = false

    var body: some View {
        Button { isReading = true } label: {
            Label("Read and find", systemImage: "doc.text.magnifyingglass")
        }
        .buttonStyle(GhostButtonStyle())
        .accessibilityLabel("Read and search transcript")
        .sheet(isPresented: $isReading) {
            TranscriptReader(title: title, text: transcript())
        }
    }
}

private struct TranscriptReader: UIViewControllerRepresentable {
    let title: String
    let text: String
    @Environment(\.dismiss) private var dismiss

    func makeUIViewController(context: Context) -> UINavigationController {
        let content = UITextView()
        content.isEditable = false
        content.isSelectable = true
        content.isFindInteractionEnabled = true
        content.font = .preferredFont(forTextStyle: .body)
        content.adjustsFontForContentSizeCategory = true
        content.textContainerInset = UIEdgeInsets(top: 16, left: 16, bottom: 16, right: 16)
        content.text = text
        content.accessibilityIdentifier = "transcript-reader-text"

        let reader = UIViewController()
        reader.title = title
        reader.view = content
        reader.navigationItem.leftBarButtonItem = UIBarButtonItem(
            systemItem: .search,
            primaryAction: UIAction { [weak content] _ in
                content?.findInteraction?.presentFindNavigator(showingReplace: false)
            })
        reader.navigationItem.rightBarButtonItem = UIBarButtonItem(
            systemItem: .done, primaryAction: UIAction { _ in dismiss() })
        return UINavigationController(rootViewController: reader)
    }

    func updateUIViewController(_ controller: UINavigationController, context: Context) {
        // The sheet reads one completed result. Preserve the selection and
        // current find match across parent view updates.
    }
}
