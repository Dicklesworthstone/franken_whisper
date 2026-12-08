import SwiftUI
import UIKit
import UniformTypeIdentifiers

private struct DictationStartLink: View {
    let title: String
    var reviewOnly = false
    let onTap: () -> Void

    var body: some View {
        Link(destination: URL(string: reviewOnly ? "frankenwhisper://dictation-recovery" : "frankenwhisper://dictate")!) {
            Text(title)
                .font(.system(size: 14, weight: .bold))
                .foregroundStyle(.black)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color(red: 0.34, green: 0.94, blue: 0.66))
                .clipShape(RoundedRectangle(cornerRadius: 7))
        }
        .buttonStyle(.plain)
        .simultaneousGesture(TapGesture().onEnded { onTap() })
    }
}

/// Smoothly interpolates the real frequency-band energy published by the
/// containing app. No synthetic/random animation is used: silence is flat.
private final class LiveSpectrumView: UIView {
    private var target = [Float](repeating: 0, count: 14)
    private var displayed = [Float](repeating: 0, count: 14)
    private var targetLevel: Float = 0
    private var displayedLevel: Float = 0
    private var displayLink: CADisplayLink?

    override init(frame: CGRect) {
        super.init(frame: frame)
        isOpaque = false
        isAccessibilityElement = true
        accessibilityLabel = "Live microphone spectrum"
        let link = CADisplayLink(target: self, selector: #selector(animateFrame))
        link.preferredFramesPerSecond = 30
        link.add(to: .main, forMode: .common)
        displayLink = link
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    deinit { displayLink?.invalidate() }

    func update(bands: [Float], level: Float, active: Bool) {
        if active, bands.count == target.count {
            target = bands.map { min(1, max(0, $0)) }
            targetLevel = min(1, max(0, level))
            accessibilityValue = "\(Int(targetLevel * 100)) percent"
        } else {
            target = [Float](repeating: 0, count: target.count)
            targetLevel = 0
            accessibilityValue = "silent"
        }
    }

    @objc private func animateFrame() {
        displayedLevel += (targetLevel - displayedLevel) * 0.2
        for index in displayed.indices {
            displayed[index] += (target[index] - displayed[index]) * 0.24
        }
        setNeedsDisplay()
    }

    override func draw(_ rect: CGRect) {
        guard let context = UIGraphicsGetCurrentContext(), !displayed.isEmpty else { return }
        let accent = UIColor(red: 0.34, green: 0.94, blue: 0.66, alpha: 1)
        context.setFillColor(UIColor(white: 0.02, alpha: 0.65).cgColor)
        UIBezierPath(roundedRect: rect, cornerRadius: 7).fill()

        let gap: CGFloat = 2
        let horizontalPadding: CGFloat = 6
        let usableWidth = max(1, rect.width - horizontalPadding * 2)
        let barWidth = max(2, (usableWidth - gap * CGFloat(displayed.count - 1)) / CGFloat(displayed.count))
        let centerY = rect.midY
        for (index, energy) in displayed.enumerated() {
            let minimum: CGFloat = displayedLevel > 0.01 ? 2 : 1
            let height = minimum + CGFloat(energy) * max(2, rect.height - 8)
            let barRect = CGRect(
                x: horizontalPadding + CGFloat(index) * (barWidth + gap),
                y: centerY - height / 2,
                width: barWidth,
                height: height)
            context.setFillColor(accent.withAlphaComponent(0.38 + CGFloat(displayedLevel) * 0.62).cgColor)
            UIBezierPath(roundedRect: barRect, cornerRadius: barWidth / 2).fill()
        }
    }
}

/// A system-wide, local-only dictation keyboard. iOS never gives keyboard
/// extensions microphone access, so the first tap makes a visible transition
/// to the containing app, which owns capture and local inference. That app
/// keeps a time-bounded local session armed in the background; subsequent
/// Start/Finish taps stay in this keyboard and cross only the App Group.
final class KeyboardViewController: UIInputViewController {
    private final class ReviewHistory: ObservableObject {
        @Published var value: DictationQualityHistory?
    }

    private struct ReviewContents: View {
        @ObservedObject var history: ReviewHistory
        let currentSession: Bool
        let completedTranscript: (sessionID: String, text: String)?
        let selectionAction: (DictationQualityReview) -> (String, () -> Void)?

        var body: some View {
            if let history = history.value, !history.reviews.isEmpty || history.omittedCount > 0 {
                if currentSession, history.reviews.contains(where: { $0.outcome == .corrected }) {
                    Text("Select the exact original or correction in the document, then tap Refresh to replace, undo, or confirm an interrupted edit.")
                        .font(.footnote)
                }
                DictationQualityReviewList(history: history, selectionAction: selectionAction,
                                           completedTranscript: completedTranscript)
            } else {
                Text("No phrase reviews available. Your original dictation is available in Dictation options.")
                    .font(.footnote)
            }
        }
    }

    private let reviewHistory = ReviewHistory()
    private var nextReviewRead: TimeInterval = 0
    private let statusLabel = UILabel()
    private let recoveryButton = UIButton(type: .system)
    private let spectrumView = LiveSpectrumView()
    private let micButton = UIButton(type: .system)
    private let micContainer = UIView()
    private var micLinkHost: UIHostingController<DictationStartLink>?
    private var reviewHost: UIHostingController<AnyView>?
    private var reviewingSession: String?
    private var letterButtons: [UIButton] = []
    private var pollTimer: Timer?
    private var delivery: DictationDelivery?
    private var deliveryStorageAvailable = true
    private var deliveryContext = DictationKeyboardDelivery()
    private var observation: (id: UUID, document: UUID, before: String?, suffix: String)?
    private var lastRecoveryMenu: RecoveryMenuState?
    private struct RecoveryMenuState: Equatable {
        let sessionID: String
        let canEndSession: Bool
        let revision: Int
        let receipt: DictationDelivery?
        let previousSessionID: String?
        let storageAvailable: Bool
        let message: String?
    }
    private var latest = DictationSnapshot.empty
    private var isShifted = true

    override func viewDidLoad() {
        super.viewDidLoad()
        hasDictationKey = true
        view.backgroundColor = UIColor(red: 0.035, green: 0.055, blue: 0.050, alpha: 1)
        buildInterface()
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        poll()
        pollTimer?.invalidate()
        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) {
            [weak self] _ in self?.poll()
        }
    }

    override func viewDidDisappear(_ animated: Bool) {
        super.viewDidDisappear(animated)
        pollTimer?.invalidate()
        pollTimer = nil
        observation = nil
        lastDocument = nil
        deliveryContext = DictationKeyboardDelivery()
        closePhraseReview()
    }

    override func textDidChange(_ textInput: (any UITextInput)?) {
        super.textDidChange(textInput)
        guard !isShifted else { return }
        let before = textDocumentProxy.documentContextBeforeInput ?? ""
        if before.isEmpty || before.hasSuffix("\n") || before.hasSuffix(". ")
            || before.hasSuffix("! ") || before.hasSuffix("? ")
        {
            isShifted = true
            refreshLetterTitles()
        }
    }

    private func buildInterface() {
        statusLabel.font = .monospacedSystemFont(ofSize: 11, weight: .bold)
        statusLabel.textColor = accentColor
        statusLabel.numberOfLines = 1
        statusLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        spectrumView.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            spectrumView.widthAnchor.constraint(equalToConstant: 112),
            spectrumView.heightAnchor.constraint(equalToConstant: 32),
        ])

        micButton.setTitle("🎙  Start", for: .normal)
        micButton.titleLabel?.font = .systemFont(ofSize: 14, weight: .bold)
        micButton.addTarget(self, action: #selector(toggleDictation), for: .touchUpInside)
        style(micButton, accent: true)
        micButton.translatesAutoresizingMaskIntoConstraints = false
        micContainer.addSubview(micButton)

        let linkHost = UIHostingController(
            rootView: DictationStartLink(title: "🎙  Start", onTap: { [weak self] in
                self?.dictationLinkTapped()
            }))
        linkHost.view.backgroundColor = .clear
        linkHost.view.translatesAutoresizingMaskIntoConstraints = false
        addChild(linkHost)
        micContainer.addSubview(linkHost.view)
        linkHost.didMove(toParent: self)
        micLinkHost = linkHost

        NSLayoutConstraint.activate([
            micContainer.widthAnchor.constraint(equalToConstant: 104),
            micButton.leadingAnchor.constraint(equalTo: micContainer.leadingAnchor),
            micButton.trailingAnchor.constraint(equalTo: micContainer.trailingAnchor),
            micButton.topAnchor.constraint(equalTo: micContainer.topAnchor),
            micButton.bottomAnchor.constraint(equalTo: micContainer.bottomAnchor),
            linkHost.view.leadingAnchor.constraint(equalTo: micContainer.leadingAnchor),
            linkHost.view.trailingAnchor.constraint(equalTo: micContainer.trailingAnchor),
            linkHost.view.topAnchor.constraint(equalTo: micContainer.topAnchor),
            linkHost.view.bottomAnchor.constraint(equalTo: micContainer.bottomAnchor),
        ])

        recoveryButton.setImage(UIImage(systemName: "ellipsis.circle"), for: .normal)
        recoveryButton.accessibilityLabel = "Dictation options"
        recoveryButton.tintColor = accentColor
        recoveryButton.showsMenuAsPrimaryAction = true
        recoveryButton.isHidden = true
        let statusRow = UIStackView(arrangedSubviews: [spectrumView, statusLabel, recoveryButton, micContainer])
        statusRow.axis = .horizontal
        statusRow.spacing = 8
        statusRow.alignment = .center

        let row1 = letterRow("qwertyuiop")
        let row2 = letterRow("asdfghjkl")

        let shift = key("⇧", action: #selector(toggleShift))
        let row3Letters = Array("zxcvbnm").map { letterKey(String($0)) }
        let delete = key("⌫", action: #selector(deleteOneCharacter))
        let row3 = UIStackView(arrangedSubviews: [shift] + row3Letters + [delete])
        configureKeyRow(row3)

        let globe = key("🌐", action: #selector(showInputModeList))
        let comma = key(",", action: #selector(insertComma))
        let space = key("space", action: #selector(insertSpace))
        let period = key(".", action: #selector(insertPeriod))
        let enter = key("return", action: #selector(insertReturn))
        let bottom = UIStackView(arrangedSubviews: [globe, comma, space, period, enter])
        configureKeyRow(bottom)
        globe.widthAnchor.constraint(equalToConstant: 44).isActive = true
        comma.widthAnchor.constraint(equalToConstant: 36).isActive = true
        period.widthAnchor.constraint(equalToConstant: 36).isActive = true
        enter.widthAnchor.constraint(equalToConstant: 68).isActive = true

        let stack = UIStackView(arrangedSubviews: [statusRow, row1, row2, row3, bottom])
        stack.axis = .vertical
        stack.spacing = 7
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 6),
            stack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -6),
            stack.topAnchor.constraint(equalTo: view.topAnchor, constant: 8),
            stack.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -8),
            view.heightAnchor.constraint(greaterThanOrEqualToConstant: 282),
            statusRow.heightAnchor.constraint(equalToConstant: 40),
            row1.heightAnchor.constraint(equalToConstant: 42),
            row2.heightAnchor.constraint(equalToConstant: 42),
            row3.heightAnchor.constraint(equalToConstant: 42),
            bottom.heightAnchor.constraint(equalToConstant: 44),
        ])
    }

    private var accentColor: UIColor {
        UIColor(red: 0.34, green: 0.94, blue: 0.66, alpha: 1)
    }

    private func letterRow(_ letters: String) -> UIStackView {
        let row = UIStackView(arrangedSubviews: letters.map { letterKey(String($0)) })
        configureKeyRow(row)
        return row
    }

    private func configureKeyRow(_ row: UIStackView) {
        row.axis = .horizontal
        row.spacing = 4
        row.distribution = .fillEqually
    }

    private func letterKey(_ letter: String) -> UIButton {
        let button = key(letter, action: #selector(insertLetter(_:)))
        button.accessibilityIdentifier = letter
        letterButtons.append(button)
        return button
    }

    private func key(_ title: String, action: Selector) -> UIButton {
        let button = UIButton(type: .system)
        button.setTitle(title, for: .normal)
        button.titleLabel?.font = .systemFont(ofSize: 16, weight: .medium)
        button.addTarget(self, action: action, for: .touchUpInside)
        style(button, accent: false)
        return button
    }

    private func style(_ button: UIButton, accent: Bool) {
        button.setTitleColor(accent ? .black : .white, for: .normal)
        button.backgroundColor = accent ? accentColor : UIColor(white: 0.16, alpha: 1)
        button.layer.cornerRadius = 7
    }

    private var snapshotReader = DictationBridge.SnapshotReader()
    private var commandWait = DictationCommandWait()

    private func poll() {
        let snapshot = snapshotReader.read()
        let previous = latest
        latest = snapshot
        let document = textDocumentProxy.documentIdentifier
        if let session = reviewingSession {
            if session != snapshot.sessionID && session != snapshot.previousSessionID {
                closePhraseReview()
            } else if previous.sessionID != snapshot.sessionID {
                showPhraseReview(session: session)
            } else if ProcessInfo.processInfo.systemUptime >= nextReviewRead {
                refreshReviewHistory(session: session)
            }
        }
        let now = Date().timeIntervalSince1970
        let access = deliveryContext.observe(snapshot, document: document, at: now)
        reconcileInsertion()
        // Meter-only updates carry the same transcript revision. Keep them
        // off the file coordinator and document proxy insertion path.
        if reviewHost == nil, !snapshot.sessionID.isEmpty,
           previous.sessionID != snapshot.sessionID || previous.revision != snapshot.revision
            || previous.state != snapshot.state || lastDocument != document || retryDelivery || access.resumed {
            updateInsertion(snapshot, document: document, mayAttach: access.mayAttach,
                            mayInsert: access.mayInsert)
        }
        lastDocument = document
        updateRecoveryMenu(snapshot)

        if let expiresAt = snapshot.expiresAt,
           expiresAt <= now,
           snapshot.state == .armed || snapshot.state == .listening || snapshot.state == .finishing
        {
            // The host can be terminated before publishing its final idle
            // snapshot. Do not present that stale App Group value as a live
            // microphone service forever.
            statusLabel.text = "SESSION EXPIRED"
            let interrupted = snapshot.state != .armed
            showStartLink(title: interrupted ? "Open app" : "🎙  Start", reviewOnly: interrupted)
            spectrumView.update(bands: [], level: 0, active: false)
            return
        }

        if access.missingSignal {
            statusLabel.text = "NO RECENT MIC SIGNAL"
            statusLabel.accessibilityHint = "Open FrankenWhisper to check capture and recover committed words."
            showStartLink(title: "Check dictation", reviewOnly: true)
            spectrumView.update(bands: [], level: 0, active: false)
            return
        }

        if let prompt = commandWait.prompt(for: snapshot, at: ProcessInfo.processInfo.systemUptime) {
            switch prompt {
            case .waiting(let action):
                let title: String
                switch action {
                case .start: title = "Starting…"
                case .stop: title = "Finishing…"
                case .endSession: title = "Ending session…"
                }
                statusLabel.text = title.uppercased()
                showActionButton(title: title, enabled: false)
            case .openApp(let startRequested):
                statusLabel.text = "OPEN APP TO CONTINUE"
                showStartLink(title: startRequested ? "Open app to start" : "Open app", reviewOnly: !startRequested)
            }
            statusLabel.accessibilityHint = "Open FrankenWhisper if the microphone session needs attention."
            spectrumView.update(bands: [], level: 0, active: false)
            return
        }

        switch snapshot.state {
        case .armed:
            statusLabel.text = "READY · \(minutesRemaining(snapshot))m"
            showActionButton(title: "🎙  Start", enabled: true)
        case .listening:
            statusLabel.text = "● LISTENING"
            showActionButton(title: "■  Finish", enabled: true)
        case .finishing:
            statusLabel.text = "PROCESSING…"
            showActionButton(title: "Finishing…", enabled: false)
        case .failed:
            if snapshot.incompleteTranscript == true {
                statusLabel.text = "DICTATION INTERRUPTED"
                showStartLink(title: "Review dictation", reviewOnly: true)
            } else {
                statusLabel.text = "NEEDS APP"
                showStartLink(title: "🎙  Retry")
            }
        case .idle:
            statusLabel.text = hasFullAccess ? "ON-DEVICE" : "FULL ACCESS"
            showStartLink(title: "🎙  Start")
        }
        statusLabel.accessibilityHint = snapshot.message
        if !snapshot.text.isEmpty, !deliveryStorageAvailable {
            statusLabel.text = "COPY DICTATION"
        } else if !snapshot.text.isEmpty,
           delivery?.sessionID != snapshot.sessionID || delivery?.attempt != nil
            || (delivery?.hasUndeliveredText(in: snapshot) ?? true) {
            statusLabel.text = "RECOVER TEXT"
        }
        if snapshot.incompleteTranscript == true && snapshot.state != .failed {
            statusLabel.text = "SPEECH MISSED"
        }
        spectrumView.update(
            bands: snapshot.spectrum ?? [],
            level: snapshot.level ?? 0,
            active: snapshot.state == .listening)
    }

    private func minutesRemaining(_ snapshot: DictationSnapshot) -> Int {
        guard let expiresAt = snapshot.expiresAt else { return 60 }
        return max(0, Int(ceil((expiresAt - Date().timeIntervalSince1970) / 60)))
    }

    private var lastDocument: UUID?
    private var retryDelivery = false

    /// A single receipt in the keyboard's private container. A coordinated,
    /// atomic write reserves a range across controller or process restarts.
    /// If storage fails the caller still has the full transcript to copy.
    private func changeDelivery(_ change: @escaping (inout DictationDelivery?) -> Void) -> Bool {
        do {
            let directory = try FileManager.default.url(
                for: .applicationSupportDirectory, in: .userDomainMask,
                appropriateFor: nil, create: true)
            let url = directory.appendingPathComponent("dictation-delivery.json")
            var coordinationError: NSError?
            var success = false
            NSFileCoordinator().coordinate(writingItemAt: url, options: [], error: &coordinationError) { file in
                do {
                    var receipt: DictationDelivery?
                    do {
                        receipt = try JSONDecoder().decode(DictationDelivery.self, from: Data(contentsOf: file))
                    } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
                        receipt = nil
                    }
                    let previous = receipt
                    change(&receipt)
                    if let receipt, receipt != previous {
                        try JSONEncoder().encode(receipt).write(to: file, options: .atomic)
                    }
                    self.delivery = receipt
                    success = true
                } catch { /* Leave the attempt unresolved for explicit recovery. */ }
            }
            return success && coordinationError == nil
        } catch { return false }
    }

    private func updateInsertion(
        _ snapshot: DictationSnapshot, document: UUID, mayAttach: Bool, mayInsert: Bool,
        explicit: Bool = false
    ) {
        retryDelivery = false
        // New automatic text must never overwrite a host selection. The user
        // may be selecting an earlier phrase to review.
        let selection = textDocumentProxy.selectedText
        if mayInsert, !explicit, selection?.isEmpty == false {
            retryDelivery = true
            return
        }
        let before = textDocumentProxy.documentContextBeforeInput
        var prior: DictationDelivery?
        var suffix: String?
        let saved = changeDelivery { receipt in
            if receipt?.sessionID != snapshot.sessionID {
                guard mayAttach, DictationBridge.read().sessionID == snapshot.sessionID else { return }
                receipt = DictationDelivery(sessionID: snapshot.sessionID, documentID: document)
            }
            if mayInsert {
                prior = receipt
                suffix = receipt?.reserve(snapshot, document: document, explicit: explicit, before: before)
            }
        }
        deliveryStorageAvailable = saved
        guard saved, let suffix, let attempt = delivery?.attempt, let prior else { return }
        guard document == textDocumentProxy.documentIdentifier,
              before == textDocumentProxy.documentContextBeforeInput,
              selection == textDocumentProxy.selectedText else {
            // No proxy write occurred. Restore the preceding receipt, including
            // any unresolved attempt that this explicit retry superseded.
            deliveryStorageAvailable = changeDelivery { receipt in
                receipt?.restoreUnsent(attempt.id, to: prior)
            }
            retryDelivery = deliveryStorageAvailable
            return
        }
        observation = (attempt.id, document, before, suffix)
        textDocumentProxy.insertText(suffix)
        reconcileInsertion()
    }

    private func reconcileInsertion() {
        guard let pending = observation else { return }
        guard pending.document == textDocumentProxy.documentIdentifier, latest.sessionID == delivery?.sessionID,
              pending.id == delivery?.attempt?.id else {
            observation = nil
            return
        }
        guard textDocumentProxy.selectedText?.isEmpty != false,
              DictationDelivery.insertionIsVisible(
                  before: pending.before, after: textDocumentProxy.documentContextBeforeInput,
                  inserted: pending.suffix) else { return }
        if changeDelivery({ $0?.confirm(pending.id) }) {
            observation = nil
            // A newer transcript revision may have arrived while this proxy
            // was still acknowledging the preceding insertion.
            retryDelivery = delivery?.hasUndeliveredText(in: latest) ?? !latest.text.isEmpty
        }
    }

    private func updateRecoveryMenu(_ snapshot: DictationSnapshot) {
        // A quality pass can recover an entire phrase when the fast decoder
        // returned no text. Open its history on demand, outside metering.
        let hasRecoverableText = !snapshot.sessionID.isEmpty || snapshot.previousSessionID != nil
        let canEnd = snapshot.canEndSession(at: Date().timeIntervalSince1970)
        recoveryButton.isHidden = !hasRecoverableText && !canEnd
        guard hasRecoverableText || canEnd else {
            lastRecoveryMenu = nil
            recoveryButton.menu = nil
            return
        }
        let receipt = delivery?.sessionID == snapshot.sessionID ? delivery : nil
        let menuState = RecoveryMenuState(
            sessionID: snapshot.sessionID, canEndSession: canEnd,
            revision: snapshot.revision, receipt: receipt,
            previousSessionID: snapshot.previousSessionID,
            storageAvailable: deliveryStorageAvailable, message: snapshot.message)
        guard lastRecoveryMenu != menuState else { return }
        lastRecoveryMenu = menuState
        var actions: [UIAction] = []
        if canEnd {
            let session = snapshot.sessionID
            actions.append(UIAction(title: "End microphone session", image: UIImage(systemName: "mic.slash")) { [weak self] _ in
                let current = DictationBridge.read()
                guard current.sessionID == session, current.canEndSession(at: Date().timeIntervalSince1970)
                else { return }
                self?.sendCommand(.endSession, for: current)
            })
        }
        if deliveryStorageAvailable, receipt?.hasUndeliveredText(in: snapshot) ?? !snapshot.text.isEmpty {
            let title = receipt?.attempt == nil ? "Insert remaining text here" : "Retry unconfirmed text here"
            actions.append(UIAction(title: title) { [weak self] _ in
                guard let self else { return }
                let current = DictationBridge.read()
                guard current.sessionID == snapshot.sessionID else { return }
                updateInsertion(current, document: textDocumentProxy.documentIdentifier,
                                mayAttach: true, mayInsert: true, explicit: true)
                poll()
            })
        }
        if deliveryStorageAvailable, let id = receipt?.attempt?.id {
            actions.append(UIAction(title: "Mark last insertion as received") { [weak self] _ in
                guard let self else { return }
                _ = changeDelivery { $0?.confirm(id) }
                observation = nil
                retryDelivery = true
                poll()
            })
        }
        if !snapshot.sessionID.isEmpty {
            actions.append(UIAction(title: "Review phrases", image: UIImage(systemName: "text.magnifyingglass")) {
                [weak self] _ in self?.showPhraseReview(session: snapshot.sessionID)
            })
        }
        if !snapshot.text.isEmpty {
            actions.append(UIAction(title: "Copy full dictation") { _ in
                let current = DictationBridge.read()
                guard current.sessionID == snapshot.sessionID, !current.text.isEmpty else { return }
                UIPasteboard.general.setItems(
                    [[UTType.plainText.identifier: current.text]], options: [.localOnly: true])
            })
        }
        if let id = snapshot.previousSessionID {
            actions.append(UIAction(title: "Review previous phrases") {
                [weak self] _ in self?.showPhraseReview(session: id)
            })
            actions.append(UIAction(title: "Copy previous dictation") { _ in
                guard DictationBridge.read().previousSessionID == id,
                      let previous = DictationBridge.readPrevious(sessionID: id), !previous.text.isEmpty else { return }
                UIPasteboard.general.setItems(
                    [[UTType.plainText.identifier: previous.text]], options: [.localOnly: true])
            })
        }
        recoveryButton.menu = UIMenu(title: snapshot.message ?? "", children: actions)
    }

    private func refreshReviewHistory(session: String) {
        // Verdicts can arrive without a new transcript revision (including
        // when tiny emitted no words). Only an open panel polls the ledger.
        nextReviewRead = ProcessInfo.processInfo.systemUptime + 2
        let updated = DictationQualityStore.read(sessionID: session)
        if updated != reviewHistory.value {
            reviewHistory.value = updated
        }
    }

    private func showPhraseReview(session: String) {
        let snapshot = DictationBridge.read()
        guard snapshot.sessionID == session || snapshot.previousSessionID == session else {
            closePhraseReview()
            return
        }
        refreshReviewHistory(session: session)
        let completed: (sessionID: String, text: String)?
        if snapshot.sessionID == session {
            switch snapshot.state {
            case .idle, .armed, .failed: completed = (session, snapshot.text)
            case .listening, .finishing: completed = nil
            }
        } else {
            completed = DictationBridge.readPrevious(sessionID: session).map { ($0.sessionID, $0.text) }
        }
        let content = AnyView(VStack(spacing: 4) {
            HStack {
                Text("Phrase review").font(.headline)
                Spacer()
                Button("Refresh") { [weak self] in self?.showPhraseReview(session: session) }
                Button("Done") { [weak self] in self?.closePhraseReview() }
            }
            ScrollView {
                ReviewContents(history: reviewHistory, currentSession: snapshot.sessionID == session,
                               completedTranscript: completed) { [weak self] review in
                    guard let self else { return nil }
                    return self.selectionAction(review, snapshot: snapshot, history: self.reviewHistory.value?.reviews ?? [])
                }
            }
        }
        .padding(8))
        if let reviewHost {
            reviewHost.rootView = content
            return
        }
        let host = UIHostingController(rootView: content)
        reviewingSession = session
        addChild(host)
        host.view.backgroundColor = .systemBackground
        host.view.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(host.view)
        NSLayoutConstraint.activate([
            host.view.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            host.view.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            host.view.topAnchor.constraint(equalTo: view.topAnchor),
            host.view.bottomAnchor.constraint(equalTo: view.bottomAnchor)
        ])
        host.didMove(toParent: self)
        reviewHost = host
    }

    private func closePhraseReview() {
        guard let host = reviewHost else { return }
        host.willMove(toParent: nil)
        host.view.removeFromSuperview()
        host.removeFromParent()
        reviewHost = nil
        reviewingSession = nil
        reviewHistory.value = nil
        retryDelivery = true
    }

    private func selectionAction(
        _ review: DictationQualityReview, snapshot: DictationSnapshot, history: [DictationQualityReview]
    ) -> (String, () -> Void)? {
        let document = textDocumentProxy.documentIdentifier
        guard let action = hostAction(review, snapshot: snapshot, history: history, receipt: delivery, document: document)
        else { return nil }
        let title: String
        switch action {
        case .apply: title = "Replace selected original"
        case .undo: title = "Undo selected correction"
        case .confirmOriginal: title = "Confirm original is in document"
        case .confirmCorrection: title = "Confirm correction is in document"
        }
        return (title, { [weak self] in
            guard let self else { return }
            defer { self.showPhraseReview(session: review.sessionID) }
            guard let current = DictationQualityStore.read(sessionID: review.sessionID),
                  current.reviews.contains(review) else { return }
            var reservation: UUID?
            let saved = self.changeDelivery { receipt in
                guard self.hostAction(review, snapshot: DictationBridge.read(), history: current.reviews,
                                      receipt: receipt, document: document) == action else { return }
                switch action {
                case .confirmOriginal, .confirmCorrection:
                    if let id = receipt?.reviewAttempt?.id {
                        receipt?.confirmReview(id, corrected: action == .confirmCorrection)
                    }
                case .apply, .undo:
                    reservation = receipt?.reserveReview(review.utteranceID)
                }
            }
            guard saved, let reservation, let candidate = review.candidate else { return }
            // Another controller may have settled the reservation meanwhile.
            // Recheck the durable receipt and perform this single proxy edit
            // under the same file coordination as any competing resolution.
            _ = self.changeDelivery { receipt in
                guard receipt?.reviewAttempt?.id == reservation,
                      self.hostAction(review, snapshot: DictationBridge.read(), history: current.reviews,
                                      receipt: receipt, document: document)
                          == (action == .apply ? .confirmOriginal : .confirmCorrection)
                else { return }
                let replacement = action == .apply ? candidate : review.original
                self.textDocumentProxy.insertText(replacement)
                // If the host acknowledges asynchronously, retain the reservation
                // so a deliberate selection can settle it even after restart.
                guard self.textDocumentProxy.documentIdentifier == document,
                      self.textDocumentProxy.selectedText?.isEmpty != false,
                      let before = self.textDocumentProxy.documentContextBeforeInput,
                      before.utf8.suffix(replacement.utf8.count).elementsEqual(replacement.utf8),
                      review.ownsHostSelection(in: DictationBridge.read(), receipt: receipt, document: document,
                                               expected: replacement, selected: replacement,
                                               before: String(decoding: before.utf8.dropLast(replacement.utf8.count), as: UTF8.self),
                                               after: self.textDocumentProxy.documentContextAfterInput, history: current.reviews)
                else { return }
                receipt?.confirmReview(reservation, corrected: action == .apply)
            }
        })
    }

    private func hostAction(
        _ review: DictationQualityReview, snapshot: DictationSnapshot, history: [DictationQualityReview],
        receipt: DictationDelivery?, document: UUID
    ) -> DictationQualityReview.SelectionAction? {
        guard deliveryStorageAvailable, textDocumentProxy.documentIdentifier == document else { return nil }
        return review.selectionAction(in: snapshot, history: history, receipt: receipt, document: document,
                                     selected: textDocumentProxy.selectedText,
                                     before: textDocumentProxy.documentContextBeforeInput,
                                     after: textDocumentProxy.documentContextAfterInput)
    }

    private func showStartLink(title: String, reviewOnly: Bool = false) {
        guard hasFullAccess else {
            showActionButton(title: title, enabled: true)
            return
        }
        micLinkHost?.rootView = DictationStartLink(title: title, reviewOnly: reviewOnly, onTap: { [weak self] in
            self?.dictationLinkTapped()
        })
        micLinkHost?.view.isHidden = false
        micButton.isHidden = true
    }

    private func showActionButton(title: String, enabled: Bool) {
        micLinkHost?.view.isHidden = true
        micButton.isHidden = false
        micButton.setTitle(title, for: .normal)
        micButton.isEnabled = enabled
    }

    private func dictationLinkTapped() {
        statusLabel.text = "OPENING APP…"
    }

    private func sendCommand(_ action: DictationCommand.Action, for snapshot: DictationSnapshot) {
        guard hasFullAccess else {
            statusLabel.text = "FULL ACCESS NEEDED"
            return
        }
        commandWait.sent(action, for: snapshot, at: ProcessInfo.processInfo.systemUptime)
        DictationBridge.writeCommand(action, for: snapshot.sessionID)
        poll()
    }

    @objc private func toggleDictation() {
        let current = DictationBridge.read()
        guard current.sessionID == latest.sessionID, current.state == latest.state else {
            poll()
            return
        }
        switch current.state {
        case .armed:
            sendCommand(.start, for: current)
        case .listening:
            sendCommand(.stop, for: current)
        case .finishing:
            break
        case .idle, .failed:
            guard hasFullAccess else {
                statusLabel.text = "FULL ACCESS NEEDED"
                return
            }
            // Full-access starts are rendered as a SwiftUI Link. Keeping this
            // branch inert prevents a future refactor from reintroducing the
            // programmatic open that iOS 26 rejects for keyboard extensions.
            showStartLink(title: latest.state == .failed ? "🎙  Retry" : "🎙  Start")
        }
    }

    @objc private func insertLetter(_ sender: UIButton) {
        guard let letter = sender.accessibilityIdentifier else { return }
        textDocumentProxy.insertText(isShifted ? letter.uppercased() : letter)
        if isShifted {
            isShifted = false
            refreshLetterTitles()
        }
    }

    @objc private func toggleShift() {
        isShifted.toggle()
        refreshLetterTitles()
    }

    private func refreshLetterTitles() {
        for button in letterButtons {
            guard let letter = button.accessibilityIdentifier else { continue }
            button.setTitle(isShifted ? letter.uppercased() : letter, for: .normal)
        }
    }

    @objc private func showInputModeList(_ sender: UIButton, event: UIEvent) {
        handleInputModeList(from: sender, with: event)
    }

    @objc private func insertComma() { textDocumentProxy.insertText(",") }
    @objc private func insertPeriod() { textDocumentProxy.insertText(".") }
    @objc private func insertSpace() { textDocumentProxy.insertText(" ") }
    @objc private func deleteOneCharacter() { textDocumentProxy.deleteBackward() }
    @objc private func insertReturn() { textDocumentProxy.insertText("\n") }
}
