import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Shared by Live and its keyboard. The keyboard supplies the host-selection action.
struct DictationQualityReviewList: View {
    let history: DictationQualityHistory
    let selectionAction: ((DictationQualityReview) -> (String, () -> Void)?)?
    let completedTranscript: (sessionID: String, text: String)?
    @State private var previewSuggestions = false

    init(history: DictationQualityHistory,
         selectionAction: ((DictationQualityReview) -> (String, () -> Void)?)? = nil,
         completedTranscript: (sessionID: String, text: String)? = nil) {
        self.history = history
        self.selectionAction = selectionAction
        self.completedTranscript = completedTranscript
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let source = completedTranscript, history.reviews.contains(where: { $0.outcome == .corrected }) {
                DisclosureGroup("Transcript with available suggestions", isExpanded: $previewSuggestions) {
                    if previewSuggestions {
                        if let text = history.reviewedTranscript(for: source.sessionID, original: source.text) {
                            VStack(alignment: .leading, spacing: 8) {
                                Text(verbatim: text).textSelection(.enabled)
                                Button("Copy with suggestions") {
                                    UIPasteboard.general.setItems(
                                        [[UTType.plainText.identifier: text]], options: [.localOnly: true])
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                        } else {
                            Text("A suggestion no longer matches the saved dictation. Individual phrases are available below.")
                                .font(.footnote)
                        }
                    }
                }
            }
            ForEach(history.reviews.reversed(), id: \.utteranceID) { review in
                VStack(alignment: .leading, spacing: 6) {
                    Text(status(review)).font(.subheadline.weight(.semibold))
                    if review.outcome == .unreviewed, let reason = review.reason {
                        Text(reason).font(.footnote).foregroundStyle(.secondary)
                    }
                    textRow("Original", text: review.original)
                    if review.outcome == .corrected, let candidate = review.candidate {
                        textRow("Suggested", text: candidate)
                        if let action = selectionAction?(review) {
                            Button(action.0, action: action.1)
                        }
                    }
                    if let confidence = review.confidence, confidence.isFinite,
                       (0...1).contains(confidence) {
                        Text("Model confidence \(confidence, format: .percent.precision(.fractionLength(0)))")
                            .font(.caption)
                    }
                }
                Divider()
            }
            if history.omittedCount > 0 {
                Text("Earlier phrases omitted from this review: \(history.omittedCount)")
                    .font(.footnote)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func status(_ review: DictationQualityReview) -> String {
        switch review.outcome {
        case .pending: "Awaiting quality review"
        case .confirmed: "Original confirmed"
        case .corrected: "Suggested correction"
        case .unreviewed: "Phrase unreviewed"
        }
    }

    private func textRow(_ label: String, text: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label).font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Copy " + label.lowercased()) {
                    UIPasteboard.general.setItems(
                        [[UTType.plainText.identifier: text]], options: [.localOnly: true])
                }
                .font(.caption)
                .disabled(text.isEmpty)
            }
            if text.isEmpty {
                Text("No words from the fast model.").font(.footnote).foregroundStyle(.secondary)
            } else {
                Text(verbatim: text).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}
