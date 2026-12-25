import Foundation
import Testing

@testable import IronMLXAppCore

@Test func serveArgumentsStartAppDaemonWithoutModel() {
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068
    )

    #expect(config.arguments == [
        "--data-root", defaultDataRootPath,
        "serve",
        "--host", "127.0.0.1",
        "--port", "9068",
        "--network-mode", "local",
    ] + defaultDataPathArguments)
}

/// The App passes the backend's former implicit defaults explicitly; with the
/// variable unset they equal `~/.ironmlx/...` exactly.
private var defaultDataRootPath: String {
    IronMLXDataRoot.url.path
}

private var defaultDataPathArguments: [String] {
    [
        "--voice-profile-dir", defaultDataRootPath + "/audio/voices",
        "--active-kv-offload-dir", defaultDataRootPath + "/cache/active_kv_offload",
    ]
}

/// Outside tests (no variable, not a test process) the App root is the
/// backend's own default, and the explicit flags carry the old default values.
@Test func defaultBackendDataPathsEqualTheBackendDefaults() {
    let home = URL(fileURLWithPath: "/Users/tester", isDirectory: true)
    let resolution = IronMLXDataRoot.resolve(environmentValue: nil, home: home, testRoot: nil) { _ in }
    #expect(resolution.url.path == "/Users/tester/.ironmlx")
    #expect(resolution.displayPath("cache/paged_prefix_cache") == "~/.ironmlx/cache/paged_prefix_cache")

    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        dataRootURL: resolution.url
    )
    #expect(Array(config.arguments.prefix(2)) == ["--data-root", "/Users/tester/.ironmlx"])
    #expect(config.arguments.suffix(4) == [
        "--voice-profile-dir", "/Users/tester/.ironmlx/audio/voices",
        "--active-kv-offload-dir", "/Users/tester/.ironmlx/cache/active_kv_offload",
    ])
}

@Test func serveArgumentsUseIsolatedDFlash2ActorAndOmitIncompatibleDaemonFlags() {
    let options = BackendLaunchOptions(
        prefillChunkSize: 512,
        bMax: 3,
        admissionDeadlineMs: 50,
        admissionQueueMax: 7,
        maxCacheCap: 32768,
        schedulerProfile: "/tmp/profile.json",
        schedulerAutotuneReport: true,
        kvQuant: "turbo4",
        pagedPrefixCacheDir: "/tmp/prefix",
        prefixLruCacheMaxBytes: 2_147_483_648,
        activeKvOffload: true,
        maxLoadedModels: 4,
        modelTtlMinutes: 30
    )
    let runtime = ModelDFlash2Runtime(
        targetModelID: "target",
        targetModelDir: "/models/target",
        draftModelID: "draft",
        draftModelDir: "/models/draft",
        checkpointBlockSize: 8,
        blockSize: 4,
        draftBits: 8,
        tensorBatchMaxWidth: 6,
        maxCacheCap: 65_536
    )
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options,
        dflash2Runtime: runtime
    )

    #expect(argumentValue("--model", in: config.arguments) == "/models/target")
    #expect(argumentValue("--model-id", in: config.arguments) == "target")
    #expect(argumentValue("--dflash2-model-dir", in: config.arguments) == "/models/draft")
    #expect(argumentValue("--dflash2-block-size", in: config.arguments) == "4")
    #expect(argumentValue("--dflash2-draft-bits", in: config.arguments) == "8")
    #expect(argumentValue("--dflash2-tensor-batch-max-width", in: config.arguments) == "6")
    #expect(argumentValue("--max-sequences", in: config.arguments) == "3")
    #expect(argumentValue("--max-cache-cap", in: config.arguments) == "65536")
    #expect(!config.arguments.contains("--scheduler-profile"))
    #expect(!config.arguments.contains("--kv-quant"))
    #expect(argumentValue("--paged-prefix-cache-dir", in: config.arguments) == "/tmp/prefix")
    #expect(!config.arguments.contains("--ssd-prefix-cache-max-gb"))
    #expect(argumentValue("--prefix-lru-cache-max-bytes", in: config.arguments) == "2147483648")
    #expect(!config.arguments.contains("--active-kv-offload"))
    // Speech and other models run beside the target under the same limits.
    #expect(argumentValue("--max-loaded-models", in: config.arguments) == "4")
    #expect(argumentValue("--model-ttl-minutes", in: config.arguments) == "30")
}

@Test func dflash2LaunchCarriesTheModelsSavedLoadAndRequestDefaults() {
    func arguments(ngramTable: String?, defaults: BackendSamplingDefaults) -> [String] {
        BackendLaunchConfiguration(
            executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
            host: "127.0.0.1",
            port: 9068,
            options: BackendLaunchOptions(),
            dflash2Runtime: ModelDFlash2Runtime(
                targetModelID: "target",
                targetModelDir: "/models/target",
                draftModelID: "draft",
                draftModelDir: "/models/draft",
                checkpointBlockSize: 8,
                blockSize: 8,
                draftBits: 4,
                ngramTable: ngramTable,
                samplingDefaults: defaults
            )
        ).arguments
    }
    let set = arguments(ngramTable: "stream", defaults: BackendSamplingDefaults(
        defaultMaxOutputTokens: 512, temperature: 0, topP: 0.95, topK: 20, repetitionPenalty: 1.1))
    #expect(argumentValue("--ngram-table", in: set) == "stream")
    #expect(argumentValue("--default-temperature", in: set) == "0.0")
    #expect(argumentValue("--default-top-p", in: set) == "0.95")
    #expect(argumentValue("--default-top-k", in: set) == "20")
    #expect(argumentValue("--default-repetition-penalty", in: set) == "1.1")
    #expect(argumentValue("--default-max-output-tokens", in: set) == "512")
    let unset = arguments(ngramTable: nil, defaults: .empty)
    #expect(!unset.contains("--ngram-table"))
    #expect(!unset.contains { $0.hasPrefix("--default-") })
}

@Test func eightBitAttentionCacheIsTheModelsOwnChoice() {
    func arguments(kvQuant: String?, kvPrecision: String?) -> [String] {
        BackendLaunchConfiguration(
            executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
            host: "127.0.0.1",
            port: 9068,
            options: BackendLaunchOptions(kvQuant: kvQuant),
            dflash2Runtime: ModelDFlash2Runtime(
                targetModelID: "target",
                targetModelDir: "/models/target",
                draftModelID: "draft",
                draftModelDir: "/models/draft",
                checkpointBlockSize: 8,
                blockSize: 8,
                draftBits: 4,
                kvPrecision: kvPrecision
            )
        ).arguments
    }

    #expect(argumentValue("--kv-quant", in: arguments(kvQuant: "k3v4", kvPrecision: "int8")) == "int8")
    #expect(argumentValue("--kv-quant", in: arguments(kvQuant: "k3v4", kvPrecision: "bf16")) == "bf16")
    #expect(!arguments(kvQuant: "k3v4", kvPrecision: nil).contains("--kv-quant"))
    // The global compression setting no longer offers it.
    #expect(BackendLaunchOptions.normalizedKVQuant("int8") == nil)
    #expect(BackendLaunchOptions.normalizedKVQuant("k3v4") == "k3v4")
}

private func dflash2CacheLaunchArguments(config: AppConfig) -> [String] {
    BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: BackendLaunchOptions(config: config, physicalMemoryBytes: 64 * 1024 * 1024 * 1024),
        dflash2Runtime: ModelDFlash2Runtime(
            targetModelID: "target",
            targetModelDir: "/models/target",
            draftModelID: "draft",
            draftModelDir: "/models/draft",
            checkpointBlockSize: 8,
            blockSize: 8,
            draftBits: 4,
            tensorBatchMaxWidth: 1,
            maxCacheCap: 65_536
        )
    ).arguments
}

@Test func dflash2LaunchPassesSSDCacheArguments() {
    let arguments = dflash2CacheLaunchArguments(
        config: AppConfig(hotCache: 8, coldCache: 20, cacheEnable: true, cacheDir: "/tmp/cache")
    )

    #expect(argumentValue("--paged-prefix-cache-dir", in: arguments) == "/tmp/cache")
    #expect(argumentValue("--ssd-prefix-cache-max-gb", in: arguments) == "20")
    #expect(arguments.contains("--prefix-lru-cache-max-bytes"))
}

@Test func dflash2LaunchOmitsSSDCacheArgumentsWhenCacheDisabled() {
    let arguments = dflash2CacheLaunchArguments(
        config: AppConfig(coldCache: 20, cacheEnable: false, cacheDir: "/tmp/cache")
    )

    #expect(!arguments.contains("--paged-prefix-cache-dir"))
    #expect(!arguments.contains("--ssd-prefix-cache-max-gb"))
    #expect(!arguments.contains("--prefix-lru-cache-max-bytes"))
}

private func argumentValue(_ flag: String, in arguments: [String]) -> String? {
    guard let index = arguments.firstIndex(of: flag), arguments.indices.contains(index + 1) else {
        return nil
    }
    return arguments[index + 1]
}

@Test func serveArgumentsIncludePersistedBackendRuntimeSettings() {
    let options = BackendLaunchOptions(
        prefillChunkSize: 1024,
        bMax: 4,
        admissionDeadlineMs: 9,
        admissionQueueMax: 24,
        maxCacheCap: 32768,
        decodeCadenceMidChunkCap: 128,
        schedulerProfile: "/tmp/scheduler-profile.json",
        schedulerAutotuneReport: true
    )
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments == [
        "--data-root", defaultDataRootPath,
        "serve",
        "--host", "127.0.0.1",
        "--port", "9068",
        "--network-mode", "local",
    ] + defaultDataPathArguments + [
        "--prefill-chunk-size", "1024",
        "--max-sequences", "4",
        "--admission-deadline-ms", "9",
        "--admission-queue-max", "24",
        "--max-cache-cap", "32768",
        "--decode-cadence-mid-chunk-cap", "128",
        "--scheduler-profile", "/tmp/scheduler-profile.json",
        "--scheduler-autotune-report",
    ])
}

@Test func lanServeArgumentsUseSelectedAddressAndStdinBootstrap() {
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        networkMode: "lan",
        lanHost: "192.168.1.24",
        securityBootstrapStdin: true
    )

    #expect(config.arguments == [
        "--data-root", defaultDataRootPath,
        "serve", "--host", "127.0.0.1", "--port", "9068",
        "--network-mode", "lan", "--lan-host", "192.168.1.24",
        "--security-bootstrap-stdin",
    ] + defaultDataPathArguments)
}

@Test func backendLaunchOptionsMapDashboardMaxSequencesToBMax() {
    let config = AppConfig(maxSequences: 6)

    #expect(BackendLaunchOptions(config: config).bMax == 6)
}

@Test func backendLaunchOptionsPreferDashboardMaxSequencesOverStaleInternalBMax() throws {
    let json = """
    {
      "host": "127.0.0.1",
      "port": 9068,
      "language": "zh-Hans",
      "max_sequences": 1,
      "b_max": 16
    }
    """
    let config = try JSONDecoder().decode(AppConfig.self, from: Data(json.utf8))

    #expect(BackendLaunchOptions(config: config).bMax == 1)
}

@Test func serveArgumentsUseMaxSequencesForDashboardMaxSequences() {
    let options = BackendLaunchOptions(config: AppConfig(maxSequences: 6))
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments.contains("--max-sequences"))
    #expect(!config.arguments.contains("--b-max"))
}

@Test func serveArgumentsIncludeMaxLoadedModelsForEnginePoolCapacity() {
    let options = BackendLaunchOptions(config: AppConfig(maxModels: 3))
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments.contains("--max-loaded-models"))
    #expect(config.arguments.contains("3"))
}

@Test func serveArgumentsIncludeConfiguredMemoryLimits() {
    let options = BackendLaunchOptions(
        config: AppConfig(memLimitTotal: 64, memLimitModel: 40)
    )
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments.contains("--memory-limit-total-gb"))
    #expect(config.arguments.contains("64"))
    #expect(config.arguments.contains("--memory-limit-model-gb"))
    #expect(config.arguments.contains("40"))
}

@Test func serveArgumentsOmitAutomaticMemoryLimits() {
    let options = BackendLaunchOptions(
        config: AppConfig(memLimitTotal: 0, memLimitModel: 0)
    )
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(!config.arguments.contains("--memory-limit-total-gb"))
    #expect(!config.arguments.contains("--memory-limit-model-gb"))
}

@Test func serveArgumentsIncludeModelTTLWhenEnabled() {
    let options = BackendLaunchOptions(config: AppConfig(modelTtlMinutes: 30))
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments.contains("--model-ttl-minutes"))
    #expect(config.arguments.contains("30"))
}

@Test func backendLaunchOptionsUseDefaultModelTTLForAppMode() {
    let options = BackendLaunchOptions(config: AppConfig())

    #expect(options.modelTtlMinutes == BackendLaunchOptions.defaultModelTtlMinutes)
}

@Test func serveArgumentsOmitModelTTLWhenDisabled() {
    let options = BackendLaunchOptions(config: AppConfig(modelTtlMinutes: 0))
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(!config.arguments.contains("--model-ttl-minutes"))
}

@Test func serveArgumentsIncludePersistedKVQuantSetting() {
    let options = BackendLaunchOptions(config: AppConfig(cacheEnable: false, kvQuant: "turbo4"))
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments.contains("--kv-quant"))
    #expect(config.arguments.contains("turbo4"))
}

@Test func serveArgumentsOmitActiveKVOffloadByDefault() {
    let options = BackendLaunchOptions(config: AppConfig())
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(!config.arguments.contains("--active-kv-offload"))
}

@Test func serveArgumentsIncludeActiveKVOffloadWhenEnabled() {
    let options = BackendLaunchOptions(config: AppConfig(activeKvOffload: true))
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments.contains("--active-kv-offload"))
}

@Test func serveArgumentsMapLegacyAdaptiveKVQuantToK3V4() {
    let options = BackendLaunchOptions(config: AppConfig(cacheEnable: false, kvQuant: "adaptive"))
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments.suffix(2) == ["--kv-quant", "k3v4"])
}

@Test func backendLaunchOptionsAllowCacheAndKVQuantTogether() {
    let options = BackendLaunchOptions(
        config: AppConfig(cacheEnable: true, cacheDir: "/tmp/cache", kvQuant: "k3v4")
    )

    #expect(options.validationError == nil)
    #expect(options.isValid == true)
}

@Test func serveArgumentsIncludeCacheAndKVQuantFlagsTogether() {
    let options = BackendLaunchOptions(
        config: AppConfig(cacheEnable: true, cacheDir: "/tmp/cache", kvQuant: "k3v4")
    )
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments.contains("--paged-prefix-cache-dir"))
    #expect(config.arguments.contains("/tmp/cache"))
    #expect(config.arguments.contains("--prefix-lru-cache-max-bytes"))
    #expect(config.arguments.contains("--ssd-prefix-cache-max-gb"))
    #expect(config.arguments.suffix(2) == ["--kv-quant", "k3v4"])
}

@Test func serveArgumentsIncludeManualHotCacheLimit() {
    let options = BackendLaunchOptions(
        config: AppConfig(
            hotCache: 4,
            cacheEnable: true,
            cacheDir: "/tmp/ironmlx-prefix-cache",
            kvQuant: "none"
        ),
        physicalMemoryBytes: 128 * 1024 * 1024 * 1024
    )
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments.contains("--paged-prefix-cache-dir"))
    #expect(config.arguments.contains("/tmp/ironmlx-prefix-cache"))
    #expect(config.arguments.contains("--prefix-lru-cache-max-bytes"))
    #expect(config.arguments.contains(String(4 * 1024 * 1024 * 1024)))
}

@Test func serveArgumentsIncludeColdCacheLimitWhenCacheEnabled() {
    let options = BackendLaunchOptions(
        config: AppConfig(
            hotCache: 4,
            coldCache: 12,
            cacheEnable: true,
            cacheDir: "/tmp/ironmlx-prefix-cache",
            kvQuant: "none"
        ),
        physicalMemoryBytes: 128 * 1024 * 1024 * 1024
    )
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(config.arguments.contains("--ssd-prefix-cache-max-gb"))
    #expect(config.arguments.contains("12"))
}

@Test func backendLaunchOptionsDefaultColdCacheLimitFollowsFreeSpace() {
    let gib = BackendLaunchOptions.bytesPerGigabyte
    let limit = { (coldCache: Int?, freeGB: Int?) in
        BackendLaunchOptions(
            config: AppConfig(hotCache: 0, coldCache: coldCache, cacheEnable: true, cacheDir: "/tmp/cache"),
            physicalMemoryBytes: 128 * 1024 * 1024 * 1024,
            availableDiskBytes: { _ in freeGB.map { $0 * gib } }
        ).ssdPrefixCacheMaxGB
    }

    #expect(limit(nil, 300) == 30)
    #expect(limit(nil, 60) == 10)
    // A limit the user chose is kept.
    #expect(limit(10, 300) == 10)
    #expect(limit(80, 300) == 80)
}

@Test func coldCacheDefaultMigrationClearsTheRetiredDefaultOnce() throws {
    let directory = FileManager.default.temporaryDirectory
        .appendingPathComponent("ironmlx-cold-cache-migration-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let suite = "ironmlx-cold-cache-migration-\(UUID().uuidString)"
    let defaults = try #require(UserDefaults(suiteName: suite))
    defer { defaults.removePersistentDomain(forName: suite) }

    let store = AppConfigStore(url: directory.appendingPathComponent("app_config.json"))
    #expect(store.update { $0.coldCache = 10 })
    #expect(ColdCacheDefaultMigration.runIfNeeded(store: store, defaults: defaults))
    #expect(store.load().coldCache == nil)

    // Chosen after the migration, the same value stays.
    #expect(store.update { $0.coldCache = 10 })
    #expect(!ColdCacheDefaultMigration.runIfNeeded(store: store, defaults: defaults))
    #expect(store.load().coldCache == 10)

    // Another value was a choice all along.
    let other = AppConfigStore(url: directory.appendingPathComponent("other_config.json"))
    #expect(other.update { $0.coldCache = 40 })
    #expect(!ColdCacheDefaultMigration.runIfNeeded(store: other, defaults: defaults))
    #expect(other.load().coldCache == 40)
}

@Test func coldCacheCapacityPolicyDefaultIsATenthOfFreeSpaceWithinTheRange() {
    let gib = BackendLaunchOptions.bytesPerGigabyte

    #expect(ColdCacheCapacityPolicy.defaultGigabytes(availableBytes: 15 * gib) == 5)
    #expect(ColdCacheCapacityPolicy.defaultGigabytes(availableBytes: 100 * gib) == 10)
    #expect(ColdCacheCapacityPolicy.defaultGigabytes(availableBytes: 300 * gib) == 30)
    #expect(ColdCacheCapacityPolicy.defaultGigabytes(availableBytes: 1200 * gib) == 100)
    #expect(ColdCacheCapacityPolicy.defaultGigabytes(availableBytes: nil) == 10)
}

@Test func coldCacheCapacityPolicyUsesDiskSpaceAndReserve() {
    let gib = BackendLaunchOptions.bytesPerGigabyte

    #expect(ColdCacheCapacityPolicy.maximumGigabytes(availableBytes: 30 * gib) == 15)
    #expect(ColdCacheCapacityPolicy.maximumGigabytes(availableBytes: 80 * gib) == 40)
    #expect(ColdCacheCapacityPolicy.maximumGigabytes(availableBytes: 300 * gib) == 100)
    #expect(ColdCacheCapacityPolicy.maximumGigabytes(availableBytes: 12 * gib) == 2)
    #expect(ColdCacheCapacityPolicy.maximumGigabytes(availableBytes: nil) == 100)
}

@Test func backendLaunchOptionsUseAutoHotCacheLimit() {
    let options = BackendLaunchOptions(
        config: AppConfig(hotCache: 0, cacheEnable: true, cacheDir: "/tmp/cache"),
        physicalMemoryBytes: 128 * 1024 * 1024 * 1024
    )

    #expect(options.prefixLruCacheMaxBytes == 8 * 1024 * 1024 * 1024)
}

@Test func serveArgumentsOmitPrefixCacheWhenCacheDisabled() {
    let options = BackendLaunchOptions(
        config: AppConfig(hotCache: 4, cacheEnable: false, cacheDir: "/tmp/cache"),
        physicalMemoryBytes: 128 * 1024 * 1024 * 1024
    )
    let config = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: options
    )

    #expect(!config.arguments.contains("--paged-prefix-cache-dir"))
    #expect(!config.arguments.contains("--prefix-lru-cache-max-bytes"))
    #expect(!config.arguments.contains("--ssd-prefix-cache-max-gb"))
}

private func dflash2LaunchArguments(config appConfig: AppConfig) -> [String] {
    let runtime = ModelDFlash2Runtime(
        targetModelID: "target",
        targetModelDir: "/models/target",
        draftModelID: "draft",
        draftModelDir: "/models/draft",
        checkpointBlockSize: 8,
        blockSize: 8,
        draftBits: 4,
        tensorBatchMaxWidth: nil,
        maxCacheCap: nil
    )
    return BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
        host: "127.0.0.1",
        port: 9068,
        options: BackendLaunchOptions(config: appConfig),
        dflash2Runtime: runtime
    ).arguments
}

@Test func dflash2ArgumentsKeepM5ProfileAutomaticByDefault() {
    #expect(!dflash2LaunchArguments(config: AppConfig()).contains("--m5-dflash2-profile"))
    #expect(
        !dflash2LaunchArguments(config: AppConfig(m5Dflash2Profile: true))
            .contains("--m5-dflash2-profile"))
}

@Test func dflash2ArgumentsTurnM5ProfileOffWhenDisabled() {
    let arguments = dflash2CacheLaunchArguments(config: AppConfig(m5Dflash2Profile: false))
    #expect(argumentValue("--m5-dflash2-profile", in: arguments) == "off")
}

@Test func dflash2ArgumentsKeepAneAutomaticByDefaultAndPassOffWhenDisabled() {
    #expect(!dflash2LaunchArguments(config: AppConfig()).contains("--ane"))
    #expect(!dflash2LaunchArguments(config: AppConfig(ane: true)).contains("--ane"))
    let arguments = dflash2CacheLaunchArguments(config: AppConfig(ane: false))
    #expect(argumentValue("--ane", in: arguments) == "off")
    // Independent of the M5 profile choice.
    let both = dflash2LaunchArguments(config: AppConfig(m5Dflash2Profile: false, ane: false))
    #expect(argumentValue("--m5-dflash2-profile", in: both) == "off")
    #expect(argumentValue("--ane", in: both) == "off")
}

@Test func appConfigRoundTripsAneSetting() throws {
    let encoded = try JSONEncoder().encode(AppConfig(ane: false))
    let object = try JSONSerialization.jsonObject(with: encoded) as? [String: Any]
    #expect(object?["ane"] as? Bool == false)
    let decoded = try JSONDecoder().decode(AppConfig.self, from: encoded)
    #expect(decoded.ane == false)
    // A config saved before the setting existed keeps it unset (auto).
    let unset = try JSONDecoder().decode(AppConfig.self, from: JSONEncoder().encode(AppConfig()))
    #expect(unset.ane == nil)
}

@Test func appConfigRoundTripsM5ProfileSetting() throws {
    let encoded = try JSONEncoder().encode(AppConfig(m5Dflash2Profile: false))
    let object = try JSONSerialization.jsonObject(with: encoded) as? [String: Any]
    #expect(object?["m5_dflash2_profile"] as? Bool == false)
    let decoded = try JSONDecoder().decode(AppConfig.self, from: encoded)
    #expect(decoded.m5Dflash2Profile == false)
}


@Test func blankSSDCacheDirectoryKeepsAMemoryOnlyPrefixCache() {
    let gib: UInt64 = 1024 * 1024 * 1024
    // Cleared directory: no SSD store, the in-memory prefix cache stays on.
    let memoryOnly = BackendLaunchOptions(
        config: AppConfig(hotCache: 4, coldCache: 20, cacheEnable: true, cacheDir: "  "),
        physicalMemoryBytes: 128 * gib
    )
    #expect(memoryOnly.pagedPrefixCacheDir == nil)
    #expect(memoryOnly.ssdPrefixCacheMaxGB == nil)
    #expect(memoryOnly.prefixLruCacheMaxBytes == 4 * Int(gib))
    let arguments = BackendLaunchConfiguration(
        executableURL: URL(fileURLWithPath: "/tmp/ironmlx"), host: "127.0.0.1", port: 9068, options: memoryOnly
    ).arguments
    #expect(!arguments.contains("--paged-prefix-cache-dir"))
    #expect(!arguments.contains("--ssd-prefix-cache-max-gb"))
    #expect(arguments.contains("--prefix-lru-cache-max-bytes"))
    let dflash2 = dflash2CacheLaunchArguments(
        config: AppConfig(hotCache: 8, coldCache: 20, cacheEnable: true, cacheDir: "")
    )
    #expect(!dflash2.contains("--paged-prefix-cache-dir"))
    #expect(!dflash2.contains("--ssd-prefix-cache-max-gb"))
    #expect(dflash2.contains("--prefix-lru-cache-max-bytes"))
    // Never set: the default directory, as before.
    let unset = BackendLaunchOptions(
        config: AppConfig(cacheEnable: true),
        physicalMemoryBytes: 128 * gib,
        availableDiskBytes: { _ in 100 * Int(gib) }
    )
    #expect(unset.pagedPrefixCacheDir == BackendLaunchOptions.defaultPagedPrefixCacheDirectory)
    #expect(unset.ssdPrefixCacheMaxGB == 10)
    #expect(BackendLaunchOptions.ssdPrefixCacheDirectory(nil) == BackendLaunchOptions.defaultPagedPrefixCacheDirectory)
    #expect(BackendLaunchOptions.ssdPrefixCacheDirectory(" /tmp/x ") == "/tmp/x")
    #expect(BackendLaunchOptions.ssdPrefixCacheDirectory("") == nil)
}

@Test func ordinaryAndDflashLaunchesCarryAneOffWhenAneOrM5ProfileIsOff() {
    for profile in [false, true] {
        for ane in [false, true] {
            let config = AppConfig(m5Dflash2Profile: profile, ane: ane)
            let ordinary = BackendLaunchConfiguration(
                executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
                host: "127.0.0.1", port: 9068, options: BackendLaunchOptions(config: config)).arguments
            for args in [ordinary, dflash2LaunchArguments(config: config)] {
                // The App shows ANE as part of the M5 DFlash2 optimization.
                #expect(args.contains("--ane") == !(ane && profile))
                if let index = args.firstIndex(of: "--ane") { #expect(args[index + 1] == "off") }
            }
        }
    }
}

@Test func prefixPersistenceModeFollowsCacheMasterAndSupportsSyncFallback() throws {
    let app = AppConfig(prefixSaveMode: "auto", cacheEnable: true)
    let options = BackendLaunchOptions(config: app)
    let launch = BackendLaunchConfiguration(executableURL: URL(fileURLWithPath: "/tmp/ironmlx"), host: "127.0.0.1", port: 9068, options: options)
    let index = try #require(launch.arguments.firstIndex(of: "--prefix-save-mode"))
    #expect(launch.arguments[index + 1] == "auto")
    let disabled = BackendLaunchConfiguration(executableURL: URL(fileURLWithPath: "/tmp/ironmlx"), host: "127.0.0.1", port: 9068, options: BackendLaunchOptions(config: AppConfig(prefixSaveMode: "auto", cacheEnable: false)))
    #expect(!disabled.arguments.contains("--prefix-save-mode"))
    #expect(!disabled.arguments.contains("--paged-prefix-cache-dir"))
    #expect(BackendLaunchOptions(config: AppConfig()).prefixSaveMode == "auto")
    #expect(BackendLaunchOptions(config: AppConfig(prefixSaveMode: "sync")).prefixSaveMode == "sync")
    let roundtrip = try JSONDecoder().decode(AppConfig.self, from: JSONEncoder().encode(app))
    #expect(roundtrip.prefixSaveMode == "auto")
}

@Test func ssdCacheAutoAndManualAtTheSameLimitRemainDistinct() {
    for manual in [nil, 22] as [Int?] {
        let config = AppConfig(coldCache: manual, cacheEnable: true, cacheDir: "/tmp/cache")
        let options = BackendLaunchOptions(config: config, availableDiskBytes: { _ in
            220 * BackendLaunchOptions.bytesPerGigabyte
        })
        let args = BackendLaunchConfiguration(
            executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
            host: "127.0.0.1", port: 9068, options: options
        ).arguments
        #expect(argumentValue("--ssd-prefix-cache-max-gb", in: args) == "22")
        #expect(args.contains("--ssd-prefix-cache-auto") == (manual == nil))
        #expect(dflash2CacheLaunchArguments(config: config).contains("--ssd-prefix-cache-auto") == (manual == nil))
    }
}
