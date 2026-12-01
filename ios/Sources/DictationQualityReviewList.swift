import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Shared by Live and its keyboard. The keyboard supplies the host-selection action.
struct DictationQualityReviewList: View {
    let history: DictationQualityHistory
    var selectionAction: ((DictationQualityReview) -> (String, () -> Void)?)? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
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
