import Foundation

public enum BackendLaunchValidationError: Error, Equatable, LocalizedError {
    public var errorDescription: String? {
        message
    }

    public var message: String {
        switch self {
        case .localBindAddressRequired:
            return "Local mode requires a loopback host."
        case .lanBindAddressRequired:
            return "LAN mode requires a selected active LAN IP address."
        case .lanSecurityMaterialMissing:
            return "LAN mode requires API key and TLS material in Keychain."
        }
    }

    case localBindAddressRequired
    case lanBindAddressRequired
    case lanSecurityMaterialMissing
}

public struct BackendLaunchOptions: Equatable {
    public static let bytesPerGigabyte = 1_073_741_824
    public static let defaultPagedPrefixCacheDirectory = IronMLXDataRoot.current.displayPath("cache/paged_prefix_cache")
    public static let automaticHotCacheLimitBytes = 8 * bytesPerGigabyte
    public static let defaultColdCacheLimitGB = 10
    public static let defaultModelTtlMinutes = 30

    public var prefillChunkSize: Int?
    public var bMax: Int?
    public var admissionDeadlineMs: Int?
    public var admissionQueueMax: Int?
    public var maxCacheCap: Int?
    public var decodeCadenceMidChunkCap: Int?
    public var schedulerProfile: String?
    public var schedulerAutotuneReport: Bool
    public var kvQuant: String?
    public var pagedPrefixCacheDir: String?
    public var prefixLruCacheMaxBytes: Int?
    public var ssdPrefixCacheMaxGB: Int?
    public var ssdPrefixCacheAuto = false
    public var prefixSaveMode: String?
    public var activeKvOffload: Bool
    /// M5 DFlash2 profile (`--m5-dflash2-profile auto`); false passes `off`.
    public var m5DFlash2Profile: Bool
    /// Neural Engine use (`--ane auto`); false passes `off`.
    public var ane: Bool
    public var maxLoadedModels: Int?
    public var modelTtlMinutes: Int?
    public var memoryLimitTotalGB: Int?
    public var memoryLimitModelGB: Int?

    public init(
        prefillChunkSize: Int? = nil,
        bMax: Int? = nil,
        admissionDeadlineMs: Int? = nil,
        admissionQueueMax: Int? = nil,
        maxCacheCap: Int? = nil,
        decodeCadenceMidChunkCap: Int? = nil,
        schedulerProfile: String? = nil,
        schedulerAutotuneReport: Bool = false,
        kvQuant: String? = nil,
        pagedPrefixCacheDir: String? = nil,
        prefixLruCacheMaxBytes: Int? = nil,
        ssdPrefixCacheMaxGB: Int? = nil,
        prefixSaveMode: String? = nil,
        activeKvOffload: Bool = false,
        m5DFlash2Profile: Bool = true,
        ane: Bool = true,
        maxLoadedModels: Int? = nil,
        modelTtlMinutes: Int? = nil,
        memoryLimitTotalGB: Int? = nil,
        memoryLimitModelGB: Int? = nil
    ) {
        self.prefillChunkSize = prefillChunkSize
        self.bMax = bMax
        self.admissionDeadlineMs = admissionDeadlineMs
        self.admissionQueueMax = admissionQueueMax
        self.maxCacheCap = maxCacheCap
        self.decodeCadenceMidChunkCap = decodeCadenceMidChunkCap
        self.schedulerProfile = schedulerProfile
        self.schedulerAutotuneReport = schedulerAutotuneReport
        self.kvQuant = Self.normalizedKVQuant(kvQuant)
        self.pagedPrefixCacheDir = Self.normalizedPath(pagedPrefixCacheDir)
        self.prefixLruCacheMaxBytes = prefixLruCacheMaxBytes
        self.ssdPrefixCacheMaxGB = ssdPrefixCacheMaxGB
        self.prefixSaveMode = prefixSaveMode == "sync" ? "sync" : "auto"
        self.activeKvOffload = activeKvOffload
        self.m5DFlash2Profile = m5DFlash2Profile
        self.ane = ane
        self.maxLoadedModels = maxLoadedModels
        self.modelTtlMinutes = modelTtlMinutes
        self.memoryLimitTotalGB = Self.positiveGigabytes(memoryLimitTotalGB)
        self.memoryLimitModelGB = Self.positiveGigabytes(memoryLimitModelGB)
    }

    public init(
        config: AppConfig,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        availableDiskBytes: (String) -> Int? = {
            ColdCacheCapacityPolicy.availableCapacityBytes(forDirectoryPath: $0)
        }
    ) {
        let cacheEnabled = config.cacheEnable ?? true
        let prefixCacheDir = cacheEnabled ? Self.ssdPrefixCacheDirectory(config.cacheDir) : nil
        let prefixLruCacheMaxBytes = cacheEnabled
            ? Self.hotCacheLimitBytes(hotCacheGigabytes: config.hotCache, physicalMemoryBytes: physicalMemoryBytes)
            : nil
        // The SSD limit only applies to an SSD store; without a directory the prefix cache is memory-only.
        // A user who never chose a limit gets one that follows the free space.
        let ssdPrefixCacheMaxGB = prefixCacheDir.map { directory in
            config.coldCache.map { Self.coldCacheLimitGigabytes($0) }
                ?? ColdCacheCapacityPolicy.defaultGigabytes(availableBytes: availableDiskBytes(directory))
        }
        self.init(
            prefillChunkSize: config.prefillChunkSize,
            bMax: config.maxSequences,
            admissionDeadlineMs: config.admissionDeadlineMs,
            admissionQueueMax: config.admissionQueueMax,
            maxCacheCap: config.maxCacheCap,
            decodeCadenceMidChunkCap: config.decodeCadenceMidChunkCap,
            schedulerProfile: config.schedulerProfile,
            schedulerAutotuneReport: config.schedulerAutotuneReport == true,
            kvQuant: config.kvQuant,
            pagedPrefixCacheDir: prefixCacheDir,
            prefixLruCacheMaxBytes: prefixLruCacheMaxBytes,
            ssdPrefixCacheMaxGB: ssdPrefixCacheMaxGB,
            prefixSaveMode: config.prefixSaveMode,
            activeKvOffload: config.activeKvOffload == true,
            m5DFlash2Profile: config.m5Dflash2Profile != false,
            ane: config.ane != false,
            maxLoadedModels: config.maxModels,
            modelTtlMinutes: config.modelTtlMinutes ?? Self.defaultModelTtlMinutes,
            memoryLimitTotalGB: config.memLimitTotal,
            memoryLimitModelGB: config.memLimitModel
        )
        self.ssdPrefixCacheAuto = prefixCacheDir != nil && config.coldCache == nil
    }

    public static func normalizedKVQuant(_ value: String?) -> String? {
        guard let value else {
            return nil
        }
        let normalized = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch normalized {
        case "":
            return nil
        case "none", "turbo3", "turbo4", "k3v4":
            return normalized
        case "adaptive":
            return "k3v4"
        default:
            return nil
        }
    }

    public static func hotCacheLimitBytes(
        hotCacheGigabytes: Int?,
        physicalMemoryBytes: UInt64
    ) -> Int {
        if let hotCacheGigabytes, hotCacheGigabytes > 0 {
            return hotCacheGigabytes * bytesPerGigabyte
        }
        let automaticBytes = min(
            physicalMemoryBytes / 8,
            UInt64(automaticHotCacheLimitBytes)
        )
        return Int(automaticBytes)
    }

    public static func coldCacheLimitGigabytes(_ value: Int?) -> Int {
        max(value ?? defaultColdCacheLimitGB, 1)
    }

    public static func positiveGigabytes(_ value: Int?) -> Int? {
        guard let value, value > 0 else {
            return nil
        }
        return value
    }

    public var validationError: BackendLaunchValidationError? {
        return nil
    }

    public var isValid: Bool {
        validationError == nil
    }

    /// SSD prefix cache directory for a saved setting: never set → the default
    /// directory; set to blank → no SSD store (memory-only prefix cache); else the path.
    public static func ssdPrefixCacheDirectory(_ value: String?) -> String? {
        guard let value else { return defaultPagedPrefixCacheDirectory }
        return normalizedPath(value)
    }

    private static func normalizedPath(_ value: String?) -> String? {
        guard let value else {
            return nil
        }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}

public struct BackendLaunchConfiguration: Equatable {
    public var executableURL: URL
    public var metallibURL: URL?
    public var host: String
    public var port: UInt16
    public var options: BackendLaunchOptions
    public var networkMode: String
    public var lanHost: String?
    public var securityBootstrapStdin: Bool
    public var dflash2Runtime: ModelDFlash2Runtime?
    /// Root of every backend data path the App passes explicitly.
    public var dataRootURL: URL

    public init(
        executableURL: URL,
        metallibURL: URL? = nil,
        host: String,
        port: UInt16,
        options: BackendLaunchOptions = BackendLaunchOptions(),
        networkMode: String = "local",
        lanHost: String? = nil,
        securityBootstrapStdin: Bool = false,
        dflash2Runtime: ModelDFlash2Runtime? = nil,
        dataRootURL: URL = IronMLXDataRoot.url
    ) {
        self.dataRootURL = dataRootURL
        self.executableURL = executableURL
        self.metallibURL = metallibURL
        self.host = host
        self.port = port
        self.options = options
        self.networkMode = networkMode
        self.lanHost = lanHost
        self.securityBootstrapStdin = securityBootstrapStdin
        self.dflash2Runtime = dflash2Runtime
    }

    public var validationError: BackendLaunchValidationError? {
        let normalizedHost = host.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard normalizedHost == "127.0.0.1" || normalizedHost == "::1" || normalizedHost == "[::1]" else {
            return .localBindAddressRequired
        }
        if networkMode == "lan" {
            guard let lanHost, EndpointPayload.isSafeLANAddress(lanHost) else {
                return .lanBindAddressRequired
            }
            guard securityBootstrapStdin else {
                return .lanSecurityMaterialMissing
            }
        }
        return nil
    }

    public var arguments: [String] {
        var arguments: [String] = []
        if let metallibURL {
            arguments += ["--mlx-metallib", metallibURL.path]
        }
        // Every backend path under the data root is explicit, so the backend
        // never falls back to its own home-directory defaults. With the default
        // root these values equal the backend defaults.
        arguments += ["--data-root", dataRootURL.path]
        arguments += [
            "serve",
            "--host", host,
            "--port", String(port),
            "--network-mode", networkMode,
        ]
        if networkMode == "lan", let lanHost {
            arguments += ["--lan-host", lanHost]
            if securityBootstrapStdin {
                arguments.append("--security-bootstrap-stdin")
            }
        }
        arguments += [
            "--voice-profile-dir",
            dataRootURL.appendingPathComponent("audio/voices", isDirectory: true).path,
            "--active-kv-offload-dir",
            dataRootURL.appendingPathComponent("cache/active_kv_offload", isDirectory: true).path,
        ]
        // Settings present ANE under the M5 DFlash2 optimization: either off
        // keeps every path on the GPU.
        if !options.ane || !options.m5DFlash2Profile { arguments += ["--ane", "off"] }
        if let dflash2Runtime {
            arguments += [
                "--model", dflash2Runtime.targetModelDir,
                "--model-id", dflash2Runtime.targetModelID,
                "--dflash2-model-dir", dflash2Runtime.draftModelDir,
                "--dflash2-block-size", String(dflash2Runtime.blockSize),
                "--dflash2-draft-bits", String(dflash2Runtime.draftBits),
            ]
            appendIntegerFlag(
                "--dflash2-tensor-batch-max-width",
                dflash2Runtime.tensorBatchMaxWidth,
                to: &arguments
            )
            appendIntegerFlag("--prefill-chunk-size", options.prefillChunkSize, to: &arguments, allowsZero: true)
            appendIntegerFlag("--max-sequences", options.bMax, to: &arguments)
            appendIntegerFlag("--admission-queue-max", options.admissionQueueMax, to: &arguments, allowsZero: true)
            appendIntegerFlag(
                "--max-cache-cap",
                dflash2Runtime.maxCacheCap ?? options.maxCacheCap,
                to: &arguments
            )
            appendIntegerFlag("--memory-limit-total-gb", options.memoryLimitTotalGB, to: &arguments)
            appendIntegerFlag("--memory-limit-model-gb", options.memoryLimitModelGB, to: &arguments)
            // These govern the speech and other models that run beside the target.
            appendIntegerFlag("--max-loaded-models", options.maxLoadedModels, to: &arguments)
            appendIntegerFlag("--model-ttl-minutes", options.modelTtlMinutes, to: &arguments)
            if let ngramTable = dflash2Runtime.ngramTable {
                arguments += ["--ngram-table", ngramTable]
            }
            let defaults = dflash2Runtime.samplingDefaults
            if let temperature = defaults.temperature {
                arguments += ["--default-temperature", String(temperature)]
            }
            if let topP = defaults.topP {
                arguments += ["--default-top-p", String(topP)]
            }
            appendIntegerFlag("--default-top-k", defaults.topK, to: &arguments)
            if let penalty = defaults.repetitionPenalty {
                arguments += ["--default-repetition-penalty", String(penalty)]
            }
            appendIntegerFlag("--default-max-output-tokens", defaults.defaultMaxOutputTokens, to: &arguments)
            // DFlash2 takes no TurboQuant; the precision of keys and values is
            // the target's own parameter.
            if let kvPrecision = dflash2Runtime.kvPrecision {
                arguments += ["--kv-quant", kvPrecision]
            }
            appendIntegerFlag("--prefix-lru-cache-max-bytes", options.prefixLruCacheMaxBytes, to: &arguments)
            // With DFlash2 the directory only adds a disk store behind the
            // in-memory prefix cache, which it therefore requires.
            if let pagedPrefixCacheDir = options.pagedPrefixCacheDir, options.prefixLruCacheMaxBytes != nil {
                arguments += ["--paged-prefix-cache-dir", pagedPrefixCacheDir]
                appendIntegerFlag("--ssd-prefix-cache-max-gb", options.ssdPrefixCacheMaxGB, to: &arguments)
                if options.ssdPrefixCacheAuto { arguments.append("--ssd-prefix-cache-auto") }
                if options.pagedPrefixCacheDir != nil { arguments += ["--prefix-save-mode", options.prefixSaveMode ?? "auto"] }
            }
            if !options.m5DFlash2Profile {
                arguments += ["--m5-dflash2-profile", "off"]
            }
            return arguments
        }
        appendIntegerFlag("--prefill-chunk-size", options.prefillChunkSize, to: &arguments, allowsZero: true)
        appendIntegerFlag("--max-sequences", options.bMax, to: &arguments)
        appendIntegerFlag("--admission-deadline-ms", options.admissionDeadlineMs, to: &arguments, allowsZero: true)
        appendIntegerFlag("--admission-queue-max", options.admissionQueueMax, to: &arguments, allowsZero: true)
        appendIntegerFlag("--max-cache-cap", options.maxCacheCap, to: &arguments)
        appendIntegerFlag("--decode-cadence-mid-chunk-cap", options.decodeCadenceMidChunkCap, to: &arguments)
        if let schedulerProfile = options.schedulerProfile?.trimmingCharacters(in: .whitespacesAndNewlines),
           !schedulerProfile.isEmpty {
            arguments += ["--scheduler-profile", schedulerProfile]
        }
        if options.schedulerAutotuneReport {
            arguments.append("--scheduler-autotune-report")
        }
        if let pagedPrefixCacheDir = options.pagedPrefixCacheDir {
            arguments += ["--paged-prefix-cache-dir", pagedPrefixCacheDir]
        }
        appendIntegerFlag("--prefix-lru-cache-max-bytes", options.prefixLruCacheMaxBytes, to: &arguments)
        appendIntegerFlag("--ssd-prefix-cache-max-gb", options.ssdPrefixCacheMaxGB, to: &arguments)
        if options.ssdPrefixCacheAuto { arguments.append("--ssd-prefix-cache-auto") }
        if options.pagedPrefixCacheDir != nil { arguments += ["--prefix-save-mode", options.prefixSaveMode ?? "auto"] }
        appendIntegerFlag("--max-loaded-models", options.maxLoadedModels, to: &arguments)
        appendIntegerFlag("--model-ttl-minutes", options.modelTtlMinutes, to: &arguments)
        appendIntegerFlag("--memory-limit-total-gb", options.memoryLimitTotalGB, to: &arguments)
        appendIntegerFlag("--memory-limit-model-gb", options.memoryLimitModelGB, to: &arguments)
        if let kvQuant = options.kvQuant {
            arguments += ["--kv-quant", kvQuant]
        }
        if options.activeKvOffload {
            arguments.append("--active-kv-offload")
        }
        return arguments
    }

    private func appendIntegerFlag(
        _ flag: String,
        _ value: Int?,
        to arguments: inout [String],
        allowsZero: Bool = false
    ) {
        guard let value, allowsZero ? value >= 0 : value > 0 else {
            return
        }
        arguments += [flag, String(value)]
    }
}

public enum BackendBinaryResolver {
    public static func resolve() -> URL {
        BundledRuntimeLayout.expected().backendURL
    }

    public static func resolveIronBenchBinary() -> URL {
        BundledRuntimeLayout.expected().ironBenchURL
    }

    public static func resolveMetallib() -> URL {
        BundledRuntimeLayout.expected().metallibURL
    }

    public static func resolveValidatedRuntime() throws -> BundledRuntimeLayout {
        try BundledRuntimeLayout.resolve()
    }

    public static func helperArguments(
        _ commandArguments: [String],
        executableURL: URL
    ) -> [String] {
        guard isBundledBackend(executableURL) else {
            return commandArguments
        }
        return ["--mlx-metallib", resolveMetallib().path] + commandArguments
    }

    public static func validateBundledRuntimeIfNeeded(for executableURL: URL) throws {
#if IRONMLX_APP_BUNDLE
        guard isBundledBackend(executableURL) else {
            throw BackendBinaryResolverError.externalExecutableNotAllowed(executableURL.path)
        }
        _ = try resolveValidatedRuntime()
#else
        _ = executableURL
#endif
    }

    public static func validateBundledIronBenchIfNeeded(for executableURL: URL) throws {
        let isBundledIronBench = executableURL.standardizedFileURL
            == resolveIronBenchBinary().standardizedFileURL
#if IRONMLX_APP_BUNDLE
        guard isBundledIronBench else {
            throw BackendBinaryResolverError.externalExecutableNotAllowed(executableURL.path)
        }
        _ = try resolveValidatedRuntime()
#else
        _ = isBundledIronBench
#endif
    }

    private static func isBundledBackend(_ executableURL: URL) -> Bool {
        executableURL.standardizedFileURL == resolve().standardizedFileURL
    }

    public static func resolvedExecutableAndArguments(
        for configuration: BackendLaunchConfiguration
    ) -> (URL, [String]) {
        return (configuration.executableURL, configuration.arguments)
    }
}

public enum BackendBinaryResolverError: LocalizedError, Equatable {
    case externalExecutableNotAllowed(String)

    public var errorDescription: String? {
        switch self {
        case .externalExecutableNotAllowed(let path):
            return "Release App cannot launch an executable outside its App Bundle: \(path)"
        }
    }
}
