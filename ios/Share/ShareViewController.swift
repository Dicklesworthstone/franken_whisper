import UIKit
import UniformTypeIdentifiers

final class ShareViewController: UIViewController {
    private let statusLabel = UILabel()
    private let openButton = UIButton(type: .system)
    private let laterButton = UIButton(type: .system)
    private let cancelButton = UIButton(type: .system)
    private var draft: SharedMediaInbox.Draft?
    private var delivered = false
    private var cancelled = false

    deinit {
        draft?.discard()
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        configureView()
        stageSharedMedia()
    }

    private func configureView() {
        view.backgroundColor = UIColor(red: 0.002, green: 0.025, blue: 0.025, alpha: 1)
        let mark = UIImageView(image: UIImage(systemName: "waveform.badge.mic"))
        mark.tintColor = UIColor(red: 0.25, green: 0.82, blue: 0.96, alpha: 1)
        mark.preferredSymbolConfiguration = UIImage.SymbolConfiguration(pointSize: 30, weight: .bold)

        let title = UILabel()
        title.text = "SPEECH OBSERVATORY"
        title.textColor = .white
        title.font = .monospacedSystemFont(ofSize: 17, weight: .black)

        statusLabel.text = "Securing the media locally…"
        statusLabel.textColor = UIColor.white.withAlphaComponent(0.66)
        statusLabel.font = .preferredFont(forTextStyle: .subheadline)
        statusLabel.numberOfLines = 0
        statusLabel.textAlignment = .center

        var configuration = UIButton.Configuration.filled()
        configuration.title = "Send and open FrankenWhisper"
        configuration.image = UIImage(systemName: "waveform")
        configuration.imagePadding = 8
        configuration.baseBackgroundColor = UIColor(red: 0.04, green: 0.55, blue: 0.44, alpha: 1)
        configuration.cornerStyle = .capsule
        openButton.configuration = configuration
        openButton.isEnabled = false
        openButton.addTarget(self, action: #selector(openObservatory), for: .touchUpInside)

        laterButton.setTitle("Send for later", for: .normal)
        laterButton.isEnabled = false
        laterButton.addTarget(self, action: #selector(finishShare), for: .touchUpInside)
        cancelButton.setTitle("Cancel", for: .normal)
        cancelButton.tintColor = UIColor.white.withAlphaComponent(0.62)
        cancelButton.addTarget(self, action: #selector(cancelShare), for: .touchUpInside)

        let stack = UIStackView(arrangedSubviews: [mark, title, statusLabel, openButton, laterButton, cancelButton])
        stack.axis = .vertical
        stack.alignment = .center
        stack.spacing = 16
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(greaterThanOrEqualTo: view.leadingAnchor, constant: 24),
            stack.trailingAnchor.constraint(lessThanOrEqualTo: view.trailingAnchor, constant: -24),
            stack.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            stack.centerYAnchor.constraint(equalTo: view.centerYAnchor),
            statusLabel.widthAnchor.constraint(lessThanOrEqualToConstant: 360),
            openButton.heightAnchor.constraint(greaterThanOrEqualToConstant: 48),
        ])
    }

    private func stageSharedMedia() {
        let providers = (extensionContext?.inputItems as? [NSExtensionItem])?
            .compactMap(\.attachments).flatMap { $0 } ?? []
        let supported = [UTType.audio, .movie, .mpeg4Audio]
        guard let pair = providers.lazy.compactMap({ provider -> (NSItemProvider, UTType)? in
            let concrete = provider.registeredTypeIdentifiers.compactMap { UTType($0) }.first(where: { type in
                supported.contains(where: { type.conforms(to: $0) })
            })
            let type = concrete ?? supported.first(where: { provider.hasItemConformingToTypeIdentifier($0.identifier) })
            return type.map { (provider, $0) }
        }).first else {
            showFailure("Share one audio or video file to transcribe it.")
            return
        }

        pair.0.loadFileRepresentation(forTypeIdentifier: pair.1.identifier) { [weak self] url, _ in
            guard let url else {
                Task { @MainActor in self?.showFailure("The shared media could not be opened.") }
                return
            }
            do {
                let staged = try FrankenWhisperSharedStore.mediaInbox().prepare(
                    from: url,
                    preferredExtension: pair.1.preferredFilenameExtension
                )
                Task { @MainActor [weak self] in
                    guard let self, !self.cancelled else {
                        staged.discard()
                        return
                    }
                    self.draft = staged
                    self.statusLabel.text = "Open the file now or send it for the next time you open FrankenWhisper."
                    self.openButton.isEnabled = true
                    self.laterButton.isEnabled = true
                }
            } catch {
                Task { @MainActor in self?.showFailure("Could not stage that file: \(error.localizedDescription)") }
            }
        }
    }

    private func showFailure(_ message: String) {
        statusLabel.text = message
        statusLabel.textColor = UIColor(red: 0.97, green: 0.44, blue: 0.44, alpha: 1)
    }

    @objc private func openObservatory() {
        guard let url = URL(string: "frankenwhisper://new"), deliver() else { return }
        openButton.isEnabled = false
        laterButton.isEnabled = false
        extensionContext?.open(url) { [weak self] opened in
            Task { @MainActor in
                guard let self else { return }
                if opened {
                    self.extensionContext?.completeRequest(returningItems: nil)
                } else {
                    self.statusLabel.text = "File sent. Open FrankenWhisper from your Home Screen to import it."
                    self.openButton.configuration?.title = "Try opening again"
                    self.laterButton.setTitle("Done", for: .normal)
                    self.openButton.isEnabled = true
                    self.laterButton.isEnabled = true
                }
            }
        }
    }

    private func deliver() -> Bool {
        if delivered { return true }
        guard let draft else { return false }
        do {
            try FrankenWhisperSharedStore.publishSharedMedia(draft)
            self.draft = nil
            delivered = true
            cancelButton.isHidden = true
            return true
        } catch {
            showFailure(error.localizedDescription)
            return false
        }
    }

    @objc private func finishShare() {
        if deliver() { extensionContext?.completeRequest(returningItems: nil) }
    }

    @objc private func cancelShare() {
        cancelled = true
        draft?.discard()
        draft = nil
        extensionContext?.cancelRequest(withError: CocoaError(.userCancelled))
    }
}
