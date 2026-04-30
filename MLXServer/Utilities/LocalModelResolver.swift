import Foundation

/// Resolves HuggingFace model repos to local directories in ~/.cache/huggingface/hub/.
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

    /// HuggingFace cache directory (~/.cache/huggingface/hub/).
    private static let hfCacheBase: URL? = {
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache", isDirectory: true)
            .appendingPathComponent("huggingface", isDirectory: true)
            .appendingPathComponent("hub", isDirectory: true)
    }()

    /// Resolve a HuggingFace repo ID (e.g. "mlx-community/gemma-3-4b-it-4bit")
    /// to its local directory, if it exists.
    ///
    /// Returns `nil` if the model hasn't been downloaded yet.
    static func resolve(repoId: String) -> URL? {
        print("[LocalModelResolver] Resolving: \(repoId)")

        // Structure: ~/.cache/huggingface/hub/models--{org}--{name}/snapshots/{commit-hash}/
        guard let hfBase = hfCacheBase else {
            print("[LocalModelResolver]   No cache base")
            return nil
        }

        let repoSlug = repoId.replacingOccurrences(of: "/", with: "--")
        let modelBase = hfBase.appendingPathComponent("models--\(repoSlug)", isDirectory: true)

        print("[LocalModelResolver]   Checking HF cache: \(modelBase.path)")

        let snapshotsDir = modelBase.appendingPathComponent("snapshots", isDirectory: true)
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: snapshotsDir.path, isDirectory: &isDir), isDir.boolValue else {
            print("[LocalModelResolver]   No snapshots directory found")
            return nil
        }

        if let snapshotDirs = try? FileManager.default.contentsOfDirectory(at: snapshotsDir, includingPropertiesForKeys: nil) {
            print("[LocalModelResolver]   Found \(snapshotDirs.count) snapshots")
            for snapshotDir in snapshotDirs where isDirectory(snapshotDir) {
                let configPath = snapshotDir.appendingPathComponent("config.json")
                guard FileManager.default.fileExists(atPath: configPath.path) else { continue }
                guard hasCompleteWeights(at: snapshotDir) else {
                    print("[LocalModelResolver]   Snapshot missing weight files (incomplete download): \(snapshotDir.path)")
                    continue
                }
                print("[LocalModelResolver]   Found valid snapshot: \(snapshotDir.path)")
                return snapshotDir
            }
        }

        print("[LocalModelResolver]   Model not found locally")
        return nil
    }

    /// Check if a model is available locally.
    static func isAvailable(repoId: String) -> Bool {
        resolve(repoId: repoId) != nil
    }

    static func discoveredLocalModels() -> [LocalModelInfo] {
        print("[LocalModelResolver] Scanning HF cache: \(hfCacheBase?.path ?? "N/A")")
        guard let hfBase = hfCacheBase else { return [] }

        let models = discoverSystemHFModels(in: hfBase)
        print("[LocalModelResolver] Found \(models.count) models:")
        for model in models {
            print("[LocalModelResolver]   - \(model.repoId) (\(model.sizeBytes / (1024*1024)) MB)")
        }
        return models
    }

    static func discoverSystemHFModels(in base: URL) -> [LocalModelInfo] {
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

    private static func isDirectory(_ url: URL) -> Bool {
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) {
            return isDir.boolValue
        }
        return false
    }

    private static func containsModelArtifacts(at directory: URL) -> Bool {
        let configExists = FileManager.default.fileExists(
            atPath: directory.appendingPathComponent("config.json").path
        )
        return configExists && hasCompleteWeights(at: directory)
    }

    /// Returns true when the snapshot has the actual weight files on disk:
    /// either a single `model.safetensors`, or every shard listed in
    /// `model.safetensors.index.json`. Returns false for partial/interrupted downloads.
    static func hasCompleteWeights(at directory: URL) -> Bool {
        let fm = FileManager.default
        let single = directory.appendingPathComponent("model.safetensors")
        if fm.fileExists(atPath: single.path) {
            return true
        }

        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        guard fm.fileExists(atPath: indexURL.path),
              let data = try? Data(contentsOf: indexURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let weightMap = json["weight_map"] as? [String: Any]
        else {
            return false
        }

        let shardNames = Set(weightMap.values.compactMap { $0 as? String })
        guard !shardNames.isEmpty else { return false }
        return shardNames.allSatisfy { name in
            fm.fileExists(atPath: directory.appendingPathComponent(name).path)
        }
    }

    /// Delete the local cache for a model so it will be re-downloaded next time.
    @discardableResult
    static func deleteLocal(repoId: String) -> Bool {
        guard let hfBase = hfCacheBase else { return false }

        let repoSlug = repoId.replacingOccurrences(of: "/", with: "--")
        let modelBase = hfBase.appendingPathComponent("models--\(repoSlug)", isDirectory: true)
        guard FileManager.default.fileExists(atPath: modelBase.path) else { return false }

        do {
            try FileManager.default.removeItem(at: modelBase)
            print("[LocalModelResolver] Deleted cache: \(modelBase.path)")
            return true
        } catch {
            print("[LocalModelResolver] Failed to delete \(modelBase.path): \(error)")
            return false
        }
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
