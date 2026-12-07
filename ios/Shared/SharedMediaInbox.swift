import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// One accepted media handoff shared by the extension and the containing app.
/// Drafts belong to the extension until the user sends them. A nonempty
/// destination directory makes concurrent publishers fail atomically.
final class SharedMediaInbox {
    struct Draft {
        fileprivate let directory: URL
        fileprivate let name: String

        func discard() { try? FileManager.default.removeItem(at: directory) }
    }

    enum DeliveryError: LocalizedError {
        case occupied

        var errorDescription: String? {
            "A shared file is waiting. Open FrankenWhisper to import it, then send this file again."
        }
    }

    private let directory: URL
    private var claimed: URL?

    init(container: URL) {
        directory = container.appendingPathComponent("Pending Media", isDirectory: true)
    }

    func prepare(from source: URL, preferredExtension: String?) throws -> Draft {
        guard Self.isRegularFile(source) else { throw CocoaError(.fileReadInvalidFileName) }
        let manager = FileManager.default
        // Foundation chooses a temporary replacement directory on the same
        // volume as the inbox, so publication only needs a directory rename.
        let temporary = try manager.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                        appropriateFor: directory.deletingLastPathComponent(), create: true)
        let ext = preferredExtension.flatMap { $0.isEmpty ? nil : $0 } ?? source.pathExtension
        let cleaned = String(ext.lowercased().filter { $0.isLetter || $0.isNumber }.prefix(16))
        let name = UUID().uuidString + "." + (cleaned.isEmpty ? "audio" : cleaned)
        let draft = Draft(directory: temporary, name: name)
        do {
            let target = temporary.appendingPathComponent(name)
            try manager.copyItem(at: source, to: target)
            guard Self.isRegularFile(target) else { throw CocoaError(.fileReadInvalidFileName) }
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            var folder = temporary
            try folder.setResourceValues(values)
            return draft
        } catch {
            draft.discard()
            throw error
        }
    }

    func publish(_ draft: Draft) throws {
        guard Self.isRegularFile(draft.directory.appendingPathComponent(draft.name)) else {
            throw CocoaError(.fileNoSuchFile)
        }
        let status = rename(draft.directory.path, directory.path)
        guard status == 0 else {
            let code = errno
            if code == ENOTEMPTY || code == EEXIST { throw DeliveryError.occupied }
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(code))
        }
    }

    /// Importers unlink the accepted file after their asynchronous read.
    /// Keeping it here until then lets another app launch retry a killed import.
    /// All windows share a claimant on the main actor.
    func claim() -> URL? {
        guard let attributes = try? directory.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]),
              attributes.isDirectory == true && attributes.isSymbolicLink != true,
              let files = try? FileManager.default.contentsOfDirectory(at: directory,
                    includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey]),
              files.count == 1, let file = files.first, file != claimed,
              Self.isValidName(file.lastPathComponent), Self.isRegularFile(file) else { return nil }
        claimed = file
        return file
    }

    static func isValidName(_ name: String) -> Bool {
        guard name == (name as NSString).lastPathComponent else { return false }
        let url = URL(fileURLWithPath: name)
        let ext = url.pathExtension
        return UUID(uuidString: url.deletingPathExtension().lastPathComponent) != nil
            && !ext.isEmpty && ext.count <= 16 && ext.allSatisfy { $0.isLetter || $0.isNumber }
    }

    static func isRegularFile(_ url: URL) -> Bool {
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]) else { return false }
        return values.isRegularFile == true && values.isSymbolicLink != true
    }
}
