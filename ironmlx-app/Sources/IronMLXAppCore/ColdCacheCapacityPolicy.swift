import Foundation

public struct ColdCacheCapacity: Codable, Equatable {
    public var minGB: Int
    public var maxGB: Int
    public var defaultGB: Int
    public var reserveGB: Int
    public var freeGB: Int?

    public init(minGB: Int, maxGB: Int, defaultGB: Int, reserveGB: Int, freeGB: Int?) {
        self.minGB = minGB
        self.maxGB = maxGB
        self.defaultGB = defaultGB
        self.reserveGB = reserveGB
        self.freeGB = freeGB
    }

    enum CodingKeys: String, CodingKey {
        case minGB = "min_gb"
        case maxGB = "max_gb"
        case defaultGB = "default_gb"
        case reserveGB = "reserve_gb"
        case freeGB = "free_gb"
    }
}

public enum ColdCacheCapacityPolicy {
    public static let minGB = 1
    public static let hardMaxGB = 100
    public static let reserveGB = 10

    public static func capacity(
        forDirectoryPath path: String?,
        fileManager: FileManager = .default
    ) -> ColdCacheCapacity {
        let availableBytes = availableCapacityBytes(forDirectoryPath: path, fileManager: fileManager)
        return ColdCacheCapacity(
            minGB: minGB,
            maxGB: maximumGigabytes(availableBytes: availableBytes),
            defaultGB: defaultGigabytes(availableBytes: availableBytes),
            reserveGB: reserveGB,
            freeGB: freeGigabytes(availableBytes: availableBytes)
        )
    }

    public static func maximumGigabytes(availableBytes: Int?) -> Int {
        guard let availableBytes, availableBytes > 0 else {
            return hardMaxGB
        }

        let gib = BackendLaunchOptions.bytesPerGigabyte
        let hardMaxBytes = hardMaxGB * gib
        let halfAvailableBytes = availableBytes / 2
        let reserveProtectedBytes = max(0, availableBytes - reserveGB * gib)
        let candidateBytes = min(hardMaxBytes, halfAvailableBytes, reserveProtectedBytes)
        return max(minGB, candidateBytes / gib)
    }

    /// The limit of a user who never chose one: a tenth of the free space,
    /// not below `BackendLaunchOptions.defaultColdCacheLimitGB`, within what
    /// the settings allow.
    public static func defaultGigabytes(availableBytes: Int?) -> Int {
        let maxGB = maximumGigabytes(availableBytes: availableBytes)
        let floorGB = BackendLaunchOptions.defaultColdCacheLimitGB
        guard let availableBytes, availableBytes > 0 else {
            return min(floorGB, maxGB)
        }
        let tenthGB = availableBytes / 10 / BackendLaunchOptions.bytesPerGigabyte
        return min(max(floorGB, tenthGB), maxGB)
    }

    public static func availableCapacityBytes(
        forDirectoryPath path: String?,
        fileManager: FileManager = .default
    ) -> Int? {
        let volumeURL = existingVolumeURL(forDirectoryPath: path, fileManager: fileManager)
        guard let values = try? volumeURL.resourceValues(forKeys: [
            .volumeAvailableCapacityForImportantUsageKey,
            .volumeAvailableCapacityKey,
        ]) else {
            return nil
        }
        if let capacity = values.volumeAvailableCapacityForImportantUsage {
            return Int(clamping: capacity)
        }
        return values.volumeAvailableCapacity
    }

    private static func freeGigabytes(availableBytes: Int?) -> Int? {
        guard let availableBytes, availableBytes >= 0 else {
            return nil
        }
        return availableBytes / BackendLaunchOptions.bytesPerGigabyte
    }

    private static func existingVolumeURL(
        forDirectoryPath path: String?,
        fileManager: FileManager
    ) -> URL {
        let rawPath = path?.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedPath = rawPath?.isEmpty == false
            ? rawPath!
            : BackendLaunchOptions.defaultPagedPrefixCacheDirectory
        let expandedPath = (normalizedPath as NSString).expandingTildeInPath
        var url = URL(fileURLWithPath: expandedPath, isDirectory: true)
        var isDirectory = ObjCBool(false)

        while !fileManager.fileExists(atPath: url.path, isDirectory: &isDirectory) {
            let parent = url.deletingLastPathComponent()
            if parent.path == url.path {
                return URL(fileURLWithPath: "/", isDirectory: true)
            }
            url = parent
        }
        return url
    }
}

/// Settings pages before the default followed the free space wrote the default of the time on
/// every save, whatever the user changed. Once per configuration file, that value becomes "never
/// chosen"; a limit chosen afterwards is kept, the same value included.
public enum ColdCacheDefaultMigration {
    public static let retiredDefaultGB = 10

    static func key(for store: AppConfigStore) -> String {
        "ironmlx.migration.coldCacheFollowsFreeSpace:\(store.url.path)"
    }

    /// Returns whether a stored limit was cleared.
    @discardableResult
    public static func runIfNeeded(store: AppConfigStore, defaults: UserDefaults = .standard) -> Bool {
        let key = key(for: store)
        guard !defaults.bool(forKey: key) else {
            return false
        }
        let config = store.load()
        // An unreadable configuration is left to its recovery; the next launch tries again.
        guard store.recoveryIssue == nil else {
            return false
        }
        let retired = config.coldCache == retiredDefaultGB
        if retired {
            guard store.update({ $0.coldCache = nil }) else {
                return false
            }
            IronMLXAppLogger.info(
                "event=configuration_migrated kind=cold_cache_default from_gb=\(retiredDefaultGB) to=free_space"
            )
        }
        defaults.set(true, forKey: key)
        return retired
    }
}
