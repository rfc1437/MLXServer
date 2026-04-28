import Foundation

/// Resolves HuggingFace model repos to local directories.
/// Checks multiple locations:
/// 1. Sandbox cache: ~/Library/Containers/de.rfc1437.mlxserver/Data/Library/Caches/models/{org}/{name}/
/// 2. System HF cache: ~/.cache/huggingface/hub/
enum LocalModelResolver {

    struct LocalModelInfo: Identifiable, Hashable {
        let repoId: String
        let directory: URL
        let sizeBytes: Int64
        let contextLength: Int
        let loaderKinds: [ModelConfig.LoaderKind]
        let supportsImages: Bool

        var id: String { repoId }
    }

    /// Base directory where HubApi stores downloaded models (sandbox cache).
    private static let modelsBase: URL? = {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent("models", isDirectory: true)
    }()

    /// System HuggingFace cache directory (~/.cache/huggingface/hub/).
    /// Note: Requires com.apple.security.files.home-relative-directory.read entitlement
    private static let hfSystemCache: URL? = {
        // Use homeDirectoryForCurrentUser which works in sandbox with proper entitlement
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache", isDirectory: true)
            .appendingPathComponent("huggingface", isDirectory: true)
            .appendingPathComponent("hub", isDirectory: true)
    }()

    /// Resolve a HuggingFace repo ID (e.g. "mlx-community/gemma-3-4b-it-4bit")
    /// to its local directory, if it exists.
    /// Checks sandbox cache first, then system HF cache.
    ///
    /// Returns `nil` if the model hasn't been downloaded yet.
    static func resolve(repoId: String) -> URL? {
        print("[LocalModelResolver] Resolving: \(repoId)")
        
        // Check sandbox cache first
        if let base = modelsBase {
            let modelDir = base.appendingPathComponent(repoId, isDirectory: true)
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: modelDir.path, isDirectory: &isDir), isDir.boolValue {
                print("[LocalModelResolver]   Found in sandbox cache: \(modelDir.path)")
                return modelDir
            }
        }

        // Check system HF cache
        // Structure: ~/.cache/huggingface/hub/models--{org}--{name}/snapshots/{commit-hash}/
        if let hfBase = hfSystemCache {
            let repoSlug = repoId.replacingOccurrences(of: "/", with: "--")
            let modelBase = hfBase.appendingPathComponent("models--\(repoSlug)", isDirectory: true)
            
            print("[LocalModelResolver]   Checking HF cache: \(modelBase.path)")
            
            // Look for snapshots directory
            let snapshotsDir = modelBase.appendingPathComponent("snapshots", isDirectory: true)
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: snapshotsDir.path, isDirectory: &isDir), isDir.boolValue else {
                print("[LocalModelResolver]   No snapshots directory found")
                return nil
            }

            // Find the latest snapshot (commit hash directories)
            if let snapshotDirs = try? FileManager.default.contentsOfDirectory(at: snapshotsDir, includingPropertiesForKeys: nil) {
                print("[LocalModelResolver]   Found \(snapshotDirs.count) snapshots")
                for snapshotDir in snapshotDirs where isDirectory(snapshotDir) {
                    let configPath = snapshotDir.appendingPathComponent("config.json")
                    if FileManager.default.fileExists(atPath: configPath.path) {
                        print("[LocalModelResolver]   Found valid snapshot: \(snapshotDir.path)")
                        return snapshotDir
                    }
                }
            }
            print("[LocalModelResolver]   No valid snapshot found")
        }

        print("[LocalModelResolver]   Model not found locally")
        return nil
    }

    /// Check if a model is available locally.
    static func isAvailable(repoId: String) -> Bool {
        resolve(repoId: repoId) != nil
    }

    static func discoveredLocalModels() -> [LocalModelInfo] {
        var discovered: [LocalModelInfo] = []

        // Scan sandbox cache
        print("[LocalModelResolver] Scanning sandbox cache: \(modelsBase?.path ?? "N/A")")
        if let sandboxBase = modelsBase {
            let sandboxModels = discoverModels(in: sandboxBase)
            print("[LocalModelResolver] Found \(sandboxModels.count) models in sandbox cache")
            discovered += sandboxModels
        }

        // Scan system HF cache
        print("[LocalModelResolver] Scanning system HF cache: \(hfSystemCache?.path ?? "N/A")")
        if let hfBase = hfSystemCache {
            let hfModels = discoverSystemHFModels(in: hfBase)
            print("[LocalModelResolver] Found \(hfModels.count) models in HF system cache:")
            for model in hfModels {
                print("[LocalModelResolver]   - \(model.repoId) (\(model.sizeBytes / (1024*1024)) MB)")
            }
            discovered += hfModels
        }

        // Remove duplicates (same repoId) and sort
        let byRepoId = Dictionary(uniqueKeysWithValues: discovered.map { ($0.repoId, $0) })
        let finalModels = byRepoId.values.sorted { lhs, rhs in
            lhs.repoId.localizedCaseInsensitiveCompare(rhs.repoId) == .orderedAscending
        }
        print("[LocalModelResolver] Total unique models: \(finalModels.count)")
        return finalModels
    }

    /// Discover models in the system HF cache (~/.cache/huggingface/hub/)
    private static func discoverSystemHFModels(in base: URL) -> [LocalModelInfo] {
        let fileManager = FileManager.default
        let directoryKeys: Set<URLResourceKey> = [.isDirectoryKey]
        guard let modelBases = try? fileManager.contentsOfDirectory(
            at: base,
            includingPropertiesForKeys: Array(directoryKeys),
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        var discovered: [LocalModelInfo] = []

        for modelBase in modelBases {
            guard isDirectory(modelBase) else { continue }
            let dirName = modelBase.lastPathComponent
            // HF uses format: models--{org}--{name}
            guard dirName.hasPrefix("models--") else { continue }
            
            let repoId = String(dirName.dropFirst(8)) // Remove "models--" prefix (8 chars)
                .replacingOccurrences(of: "--", with: "/")

            // Look for snapshots
            let snapshotsDir = modelBase.appendingPathComponent("snapshots", isDirectory: true)
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: snapshotsDir.path, isDirectory: &isDir), isDir.boolValue else {
                continue
            }

            // Find snapshot with actual model files
            if let snapshotDirs = try? fileManager.contentsOfDirectory(at: snapshotsDir, includingPropertiesForKeys: nil) {
                for snapshotDir in snapshotDirs where isDirectory(snapshotDir) {
                    if let info = localModelInfoFromSystemCache(repoId: repoId, directory: snapshotDir) {
                        discovered.append(info)
                        break // Only add one snapshot per model
                    }
                }
            }
        }

        return discovered
    }

    private static func localModelInfoFromSystemCache(repoId: String, directory: URL) -> LocalModelInfo? {
        guard containsModelArtifacts(at: directory) else { return nil }

        let config = readJSONObject(at: directory.appendingPathComponent("config.json"))
        let tokenizerConfig = readJSONObject(at: directory.appendingPathComponent("tokenizer_config.json"))
        let supportsImages = inferredSupportsImages(
            repoDirectory: directory,
            config: config,
            tokenizerConfig: tokenizerConfig
        )
        let sizeBytes = directorySize(at: directory)
        let contextLength = inferredContextLength(config: config, tokenizerConfig: tokenizerConfig)
        let loaderKinds: [ModelConfig.LoaderKind] = supportsImages ? [.vlm, .llm] : [.llm, .vlm]

        return LocalModelInfo(
            repoId: repoId,
            directory: directory,
            sizeBytes: sizeBytes,
            contextLength: contextLength,
            loaderKinds: loaderKinds,
            supportsImages: supportsImages
        )
    }

    static func discoverModels(in base: URL) -> [LocalModelInfo] {
        let fileManager = FileManager.default
        let directoryKeys: Set<URLResourceKey> = [.isDirectoryKey]
        guard let ownerDirectories = try? fileManager.contentsOfDirectory(
            at: base,
            includingPropertiesForKeys: Array(directoryKeys),
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        var discovered: [LocalModelInfo] = []

        for ownerDirectory in ownerDirectories {
            guard isDirectory(ownerDirectory) else { continue }
            guard let repoDirectories = try? fileManager.contentsOfDirectory(
                at: ownerDirectory,
                includingPropertiesForKeys: Array(directoryKeys),
                options: [.skipsHiddenFiles]
            ) else {
                continue
            }

            for repoDirectory in repoDirectories where isDirectory(repoDirectory) {
                if let info = localModelInfo(ownerDirectory: ownerDirectory, repoDirectory: repoDirectory) {
                    discovered.append(info)
                }
            }
        }

        return discovered.sorted {
            $0.repoId.localizedCaseInsensitiveCompare($1.repoId) == .orderedAscending
        }
    }

    private static func isDirectory(_ url: URL) -> Bool {
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) {
            return isDir.boolValue
        }
        return false
    }

    private static func localModelInfo(ownerDirectory: URL, repoDirectory: URL) -> LocalModelInfo? {
        let repoId = "\(ownerDirectory.lastPathComponent)/\(repoDirectory.lastPathComponent)"
        guard containsModelArtifacts(at: repoDirectory) else { return nil }

        let config = readJSONObject(at: repoDirectory.appendingPathComponent("config.json"))
        let tokenizerConfig = readJSONObject(at: repoDirectory.appendingPathComponent("tokenizer_config.json"))
        let supportsImages = inferredSupportsImages(
            repoDirectory: repoDirectory,
            config: config,
            tokenizerConfig: tokenizerConfig
        )
        let sizeBytes = directorySize(at: repoDirectory)
        let contextLength = inferredContextLength(config: config, tokenizerConfig: tokenizerConfig)
        let loaderKinds: [ModelConfig.LoaderKind] = supportsImages ? [.vlm, .llm] : [.llm, .vlm]

        return LocalModelInfo(
            repoId: repoId,
            directory: repoDirectory,
            sizeBytes: sizeBytes,
            contextLength: contextLength,
            loaderKinds: loaderKinds,
            supportsImages: supportsImages
        )
    }

    private static func containsModelArtifacts(at directory: URL) -> Bool {
        let requiredPaths = [
            directory.appendingPathComponent("config.json").path,
            directory.appendingPathComponent("model.safetensors").path,
            directory.appendingPathComponent("model.safetensors.index.json").path,
        ]
        return requiredPaths.contains { FileManager.default.fileExists(atPath: $0) }
    }

    /// Delete the local cache for a model so it will be re-downloaded next time.
    /// Removes from both sandbox cache and system HF cache if present.
    @discardableResult
    static func deleteLocal(repoId: String) -> Bool {
        var deleted = false

        // Delete from sandbox cache
        if let base = modelsBase {
            let modelDir = base.appendingPathComponent(repoId, isDirectory: true)
            if FileManager.default.fileExists(atPath: modelDir.path) {
                do {
                    try FileManager.default.removeItem(at: modelDir)
                    print("[LocalModelResolver] Deleted sandbox cache: \(modelDir.path)")
                    deleted = true
                } catch {
                    print("[LocalModelResolver] Failed to delete \(modelDir.path): \(error)")
                }
            }
        }

        // Delete from system HF cache
        // Structure: ~/.cache/huggingface/hub/models--{org}--{name}/
        if let hfBase = hfSystemCache {
            let repoSlug = repoId.replacingOccurrences(of: "/", with: "--")
            let modelBase = hfBase.appendingPathComponent("models--\(repoSlug)", isDirectory: true)
            if FileManager.default.fileExists(atPath: modelBase.path) {
                do {
                    try FileManager.default.removeItem(at: modelBase)
                    print("[LocalModelResolver] Deleted system cache: \(modelBase.path)")
                    deleted = true
                } catch {
                    print("[LocalModelResolver] Failed to delete \(modelBase.path): \(error)")
                }
            }
        }

        return deleted
    }

    private static func readJSONObject(at url: URL) -> [String: Any]? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    private static func inferredSupportsImages(
        repoDirectory: URL,
        config: [String: Any]?,
        tokenizerConfig: [String: Any]?
    ) -> Bool {
        if config?["vision_config"] != nil {
            return true
        }
        if tokenizerConfig?["image_token"] != nil {
            return true
        }

        let metadataFiles = [
            "processor_config.json",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
        ]
        return metadataFiles.contains {
            FileManager.default.fileExists(atPath: repoDirectory.appendingPathComponent($0).path)
        }
    }

    private static func inferredContextLength(
        config: [String: Any]?,
        tokenizerConfig: [String: Any]?
    ) -> Int {
        if let value = integerValue(at: ["text_config", "max_position_embeddings"], in: config) {
            return value
        }
        if let value = integerValue(at: ["max_position_embeddings"], in: config) {
            return value
        }
        if let value = integerValue(at: ["model_max_length"], in: tokenizerConfig) {
            return value
        }
        return 0
    }

    private static func integerValue(at path: [String], in json: [String: Any]?) -> Int? {
        guard let json else { return nil }

        var current: Any = json
        for component in path {
            guard let dictionary = current as? [String: Any], let next = dictionary[component] else {
                return nil
            }
            current = next
        }

        if let number = current as? NSNumber {
            return number.intValue
        }
        return current as? Int
    }

    private static func directorySize(at directory: URL) -> Int64 {
        let keys: [URLResourceKey] = [.isRegularFileKey, .fileSizeKey]
        guard let enumerator = FileManager.default.enumerator(
            at: directory,
            includingPropertiesForKeys: keys,
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }

        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(forKeys: Set(keys)), values.isRegularFile == true else {
                continue
            }
            total += Int64(values.fileSize ?? 0)
        }
        return total
    }
}
