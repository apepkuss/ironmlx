import AppKit
import Foundation

public struct MenuBarMenuSnapshot: Equatable {
    public var state: BackendProcessState
    public var modelNames: [String]
    public var updatesEnabled: Bool
    public var configurationRecoveryAvailable: Bool
    public var language: String
    /// The one-click starter download, shown as an extra row under "Chat".
    var starterDownload: StarterDownloadState = .idle
    var starterModelName: String?
    /// Check state of "Show Floating HUD".
    public var hudVisible: Bool
    /// Check state of "HUD Click-Through", shown only while the HUD is on.
    public var hudClickThrough: Bool
    /// Check state of "Show Speed in Menu Bar".
    public var menuBarSpeedEnabled: Bool
    /// The HUD hotkey, shown on its menu item only when it was registered.
    public var hudHotKeyDisplay: String?

    public init(
        state: BackendProcessState,
        modelNames: [String],
        updatesEnabled: Bool,
        configurationRecoveryAvailable: Bool = false,
        language: String = "en",
        hudVisible: Bool = false,
        hudClickThrough: Bool = false,
        menuBarSpeedEnabled: Bool = true,
        hudHotKeyDisplay: String? = nil
    ) {
        self.hudClickThrough = hudClickThrough
        self.state = state
        self.modelNames = modelNames
        self.updatesEnabled = updatesEnabled
        self.configurationRecoveryAvailable = configurationRecoveryAvailable
        self.language = language
        self.hudVisible = hudVisible
        self.menuBarSpeedEnabled = menuBarSpeedEnabled
        self.hudHotKeyDisplay = hudHotKeyDisplay
    }

    init(
        state: BackendProcessState,
        modelNames: [String],
        updatesEnabled: Bool,
        configurationRecoveryAvailable: Bool = false,
        language: String = "en",
        starterDownload: StarterDownloadState,
        starterModelName: String?,
        hudVisible: Bool = false,
        hudClickThrough: Bool = false,
        menuBarSpeedEnabled: Bool = true,
        hudHotKeyDisplay: String? = nil
    ) {
        self.init(
            state: state,
            modelNames: modelNames,
            updatesEnabled: updatesEnabled,
            configurationRecoveryAvailable: configurationRecoveryAvailable,
            language: language,
            hudVisible: hudVisible,
            hudClickThrough: hudClickThrough,
            menuBarSpeedEnabled: menuBarSpeedEnabled,
            hudHotKeyDisplay: hudHotKeyDisplay
        )
        self.starterDownload = starterDownload
        self.starterModelName = starterModelName
    }
}

@MainActor
public enum MenuBarMenuBuilder {
    nonisolated static func snapshotModelNames(
        cached: [String]?,
        config: AppConfig,
        state: BackendProcessState
    ) -> [String] {
        guard state == .running || state == .starting || state == .recovering || state == .degraded else {
            return []
        }
        if let cached {
            return cached
        }
        return config.restoredModelReferences
    }

    nonisolated static func modelNames(from loadedModels: [BackendLoadedModelInfo], fallback: String? = nil) -> [String] {
        var seen = Set<String>()
        var names: [String] = []
        for model in loadedModels {
            let name = firstNonEmpty(model.id, model.model, model.path)
            guard let name, seen.insert(name).inserted else {
                continue
            }
            names.append(name)
        }
        if names.isEmpty, let fallback = trimmedNonEmpty(fallback) {
            names.append(fallback)
        }
        return names
    }

    /// Builds the status item menu. `statusCard`, when given, becomes the first item's view,
    /// followed by a separator; every other item is the same with or without it.
    public static func makeMenu(
        snapshot: MenuBarMenuSnapshot,
        target: AnyObject?,
        statusCard: NSView? = nil
    ) -> NSMenu {
        let menu = NSMenu()
        menu.autoenablesItems = false

        if let statusCard {
            let card = NSMenuItem()
            card.view = statusCard
            menu.addItem(card)
            menu.addItem(.separator())
        }

        addStatus(snapshot.state, language: snapshot.language, to: menu)
        addModelRows(snapshot.modelNames, to: menu)
        menu.addItem(.separator())

        menu.addItem(
            item(
                localized(.dashboard, language: snapshot.language),
                #selector(MenuBarController.openDashboard(_:)),
                "d",
                target: target,
                symbol: "square.grid.2x2"
            )
        )
        menu.addItem(
            item(
                localized(.chat, language: snapshot.language),
                #selector(MenuBarController.openChat(_:)),
                "",
                target: target,
                symbol: "bubble.left.and.bubble.right"
            )
        )
        addStarterRow(snapshot, target: target, to: menu)
        menu.addItem(.separator())

        addGlanceToggles(snapshot, target: target, to: menu)
        menu.addItem(.separator())

        addBackendControlItems(snapshot.state, language: snapshot.language, target: target, to: menu)
        menu.addItem(.separator())

        if snapshot.configurationRecoveryAvailable {
            menu.addItem(
                item(
                    localized(.configurationRecovery, language: snapshot.language),
                    #selector(MenuBarController.showConfigurationRecovery(_:)),
                    "",
                    target: target,
                    symbol: "exclamationmark.triangle"
                )
            )
            menu.addItem(.separator())
        }

        let updates = item(
            localized(.updates, language: snapshot.language),
            #selector(MenuBarController.checkForUpdates(_:)),
            "",
            target: target,
            symbol: "arrow.down.circle"
        )
        updates.isEnabled = snapshot.updatesEnabled
        menu.addItem(updates)
        menu.addItem(.separator())

        menu.addItem(
            item(
                localized(.quit, language: snapshot.language),
                #selector(MenuBarController.quit(_:)),
                "q",
                target: target,
                symbol: "power"
            )
        )
        return menu
    }

    /// The HUD hotkey shown on "Show Floating HUD": ⌃⌥⌘H. Display only; the hotkey itself is
    /// registered system-wide elsewhere.
    static let hudKeyEquivalent = "h"
    static let hudKeyEquivalentModifiers: NSEvent.ModifierFlags = [.control, .option, .command]

    /// True when `event` is the ⌃⌥⌘H keystroke while the Carbon hotkey is registered. One press
    /// arrives either as the hotkey event or, while the status menu is tracking, as a key-down
    /// matching the item's key equivalent; the menu action then takes the hotkey's path.
    /// Clicks and other keyboard selections (Return on the highlighted item) are not the hotkey.
    static func isHUDHotKeyKeystroke(_ event: NSEvent?, hotKeyRegistered: Bool) -> Bool {
        guard hotKeyRegistered, let event, event.type == .keyDown else {
            return false
        }
        let modifiers = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            .intersection([.control, .option, .command, .shift])
        return modifiers == hudKeyEquivalentModifiers
            && event.charactersIgnoringModifiers?.lowercased() == hudKeyEquivalent
    }

    private static func addGlanceToggles(_ snapshot: MenuBarMenuSnapshot, target: AnyObject?, to menu: NSMenu) {
        let hud = item(
            GlanceText.localized(.showHUD, language: snapshot.language),
            #selector(MenuBarController.toggleHUD(_:)),
            "",
            target: target,
            symbol: "macwindow.on.rectangle"
        )
        hud.state = snapshot.hudVisible ? .on : .off
        if snapshot.hudHotKeyDisplay != nil {
            hud.keyEquivalent = hudKeyEquivalent
            hud.keyEquivalentModifierMask = hudKeyEquivalentModifiers
        }
        menu.addItem(hud)

        // Always built, hidden while the HUD is off, so turning the HUD on with the hotkey can
        // reveal it in place without rebuilding the menu.
        let clickThrough = item(
            GlanceText.localized(.menuHUDClickThrough, language: snapshot.language),
            #selector(MenuBarController.toggleHUDClickThrough(_:)),
            "",
            target: target,
            symbol: "cursorarrow.motionlines"
        )
        clickThrough.state = snapshot.hudClickThrough ? .on : .off
        clickThrough.isHidden = !snapshot.hudVisible
        menu.addItem(clickThrough)

        let speed = item(
            GlanceText.localized(.menuBarSpeed, language: snapshot.language),
            #selector(MenuBarController.toggleMenuBarSpeed(_:)),
            "",
            target: target,
            symbol: "speedometer"
        )
        speed.state = snapshot.menuBarSpeedEnabled ? .on : .off
        menu.addItem(speed)
    }

    /// Tag of the starter download row, so its title can change while the menu is open.
    static let starterRowTag = 0x5354_4152

    private static func addStarterRow(_ snapshot: MenuBarMenuSnapshot, target: AnyObject?, to menu: NSMenu) {
        guard let title = starterRowTitle(
            snapshot.starterDownload, modelName: snapshot.starterModelName, language: snapshot.language
        ) else { return }
        let row: NSMenuItem
        if starterRowOpensChat(snapshot.starterDownload) {
            row = item(title, #selector(MenuBarController.openChat(_:)), "", target: target, symbol: "checkmark.circle")
        } else {
            row = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            row.isEnabled = false
            row.image = symbolImage("arrow.down.circle")
        }
        row.tag = starterRowTag
        menu.addItem(row)
    }

    /// The ready and failed rows open the chat entry (which shows the retry);
    /// progress rows are information only.
    nonisolated static func starterRowOpensChat(_ state: StarterDownloadState) -> Bool {
        switch state {
        case .ready, .failed: true
        case .idle, .probing, .downloading, .paused, .loading: false
        }
    }

    nonisolated static func starterRowTitle(
        _ state: StarterDownloadState, modelName: String?, language: String
    ) -> String? {
        let name = modelName ?? ""
        let lang = normalizedLanguage(language)
        switch state {
        case .idle:
            return nil
        case let .downloading(_, fraction, _, _, _):
            let percent = "\(Int((max(0, min(1, fraction)) * 100).rounded(.down)))%"
            switch lang {
            case "zh": return "正在下载 \(name) · \(percent)"
            case "zh-Hant": return "正在下載 \(name) · \(percent)"
            case "ja": return "\(name) をダウンロード中 · \(percent)"
            case "ko": return "\(name) 다운로드 중 · \(percent)"
            default: return "Downloading \(name) · \(percent)"
            }
        case .probing:
            switch lang {
            case "zh": return "正在准备下载 \(name)"
            case "zh-Hant": return "正在準備下載 \(name)"
            case "ja": return "\(name) のダウンロードを準備中"
            case "ko": return "\(name) 다운로드 준비 중"
            default: return "Preparing to download \(name)"
            }
        case .paused:
            switch lang {
            case "zh": return "\(name) 下载已暂停"
            case "zh-Hant": return "\(name) 下載已暫停"
            case "ja": return "\(name) のダウンロードは一時停止中"
            case "ko": return "\(name) 다운로드 일시 정지됨"
            default: return "\(name) download paused"
            }
        case .loading:
            switch lang {
            case "zh": return "正在加载 \(name)"
            case "zh-Hant": return "正在載入 \(name)"
            case "ja": return "\(name) を読み込み中"
            case "ko": return "\(name) 불러오는 중"
            default: return "Loading \(name)"
            }
        case .ready:
            switch lang {
            case "zh": return "模型已就绪，开始对话"
            case "zh-Hant": return "模型已就緒，開始對話"
            case "ja": return "モデルの準備ができました。チャットを始める"
            case "ko": return "모델이 준비되었습니다. 대화 시작"
            default: return "Model ready. Start chatting"
            }
        case .failed(StarterDownloadCoordinator.modelLoadFailedCode):
            switch lang {
            case "zh": return "\(name) 已下载，但没能加载"
            case "zh-Hant": return "\(name) 已下載，但無法載入"
            case "ja": return "\(name) はダウンロード済みですが、読み込めませんでした"
            case "ko": return "\(name)을(를) 내려받았지만 불러오지 못했습니다"
            default: return "\(name) downloaded but couldn't be loaded"
            }
        case .failed:
            switch lang {
            case "zh": return "\(name) 下载未完成"
            case "zh-Hant": return "\(name) 下載未完成"
            case "ja": return "\(name) のダウンロードが完了しませんでした"
            case "ko": return "\(name) 다운로드가 완료되지 않았습니다"
            default: return "\(name) didn't finish downloading"
            }
        }
    }

    private static func addStatus(_ state: BackendProcessState, language: String, to menu: NSMenu) {
        let title: String
        let color: NSColor
        switch state {
        case .running:
            title = localized(.statusRunning, language: language)
            color = .systemGreen
        case .starting:
            title = localized(.statusStarting, language: language)
            color = .systemYellow
        case .stopping:
            title = localized(.statusStopping, language: language)
            color = .systemYellow
        case .recovering:
            title = localized(.statusRecovering, language: language)
            color = .systemOrange
        case .degraded:
            title = localized(.statusDegraded, language: language)
            color = .systemOrange
        case .failed:
            title = localized(.statusFailed, language: language)
            color = .systemRed
        case .stopped:
            title = localized(.statusStopped, language: language)
            color = .systemRed
        }
        let status = NSMenuItem(title: title, action: nil, keyEquivalent: "")
        status.isEnabled = false
        status.image = symbolImage("circle.fill", color: color)
        menu.addItem(status)
    }

    private static func addModelRows(_ modelNames: [String], to menu: NSMenu) {
        let rows = modelNames.isEmpty ? ["—"] : modelNames
        for modelName in rows {
            let shortName = modelName.split(separator: "/").last.map(String.init) ?? modelName
            let item = NSMenuItem(title: shortName, action: nil, keyEquivalent: "")
            item.isEnabled = false
            item.image = symbolImage("cube")
            menu.addItem(item)
        }
    }

    private static func addBackendControlItems(
        _ state: BackendProcessState,
        language: String,
        target: AnyObject?,
        to menu: NSMenu
    ) {
        if state == .running || state == .starting || state == .recovering || state == .degraded {
            menu.addItem(
                item(
                    localized(.stop, language: language),
                    #selector(MenuBarController.stopServer(_:)),
                    "",
                    target: target,
                    symbol: "stop.fill"
                )
            )
        } else {
            menu.addItem(
                item(
                    localized(.start, language: language),
                    #selector(MenuBarController.startServer(_:)),
                    "",
                    target: target,
                    symbol: "play.fill"
                )
            )
        }

        let restart = item(
            localized(.restart, language: language),
            #selector(MenuBarController.restartServer(_:)),
            "",
            target: target,
            symbol: "arrow.clockwise"
        )
        restart.isEnabled = state == .running || state == .degraded || state == .failed
        menu.addItem(restart)
    }

    nonisolated private static func localized(_ key: MenuTextKey, language: String) -> String {
        switch (normalizedLanguage(language), key) {
        case ("zh", .chat):
            return "对话"
        case ("zh", .dashboard):
            return "仪表盘"
        case ("zh", .stop):
            return "停止服务"
        case ("zh", .start):
            return "启动服务"
        case ("zh", .restart):
            return "重启服务"
        case ("zh", .updates):
            return "检查更新..."
        case ("zh", .configurationRecovery):
            return "配置恢复..."
        case ("zh", .quit):
            return "退出"
        case ("zh", .statusRunning):
            return "服务器运行中"
        case ("zh", .statusStarting):
            return "服务器启动中"
        case ("zh", .statusStopping):
            return "服务器停止中"
        case ("zh", .statusRecovering):
            return "服务器恢复中"
        case ("zh", .statusDegraded):
            return "服务器部分恢复"
        case ("zh", .statusFailed):
            return "服务器启动失败"
        case ("zh", .statusStopped):
            return "服务器已停止"

        case ("zh-Hant", .chat):
            return "對話"
        case ("zh-Hant", .dashboard):
            return "儀表板"
        case ("zh-Hant", .stop):
            return "停止服務"
        case ("zh-Hant", .start):
            return "啟動服務"
        case ("zh-Hant", .restart):
            return "重啟服務"
        case ("zh-Hant", .updates):
            return "檢查更新..."
        case ("zh-Hant", .configurationRecovery):
            return "設定恢復..."
        case ("zh-Hant", .quit):
            return "退出"
        case ("zh-Hant", .statusRunning):
            return "伺服器執行中"
        case ("zh-Hant", .statusStarting):
            return "伺服器啟動中"
        case ("zh-Hant", .statusStopping):
            return "伺服器停止中"
        case ("zh-Hant", .statusRecovering):
            return "伺服器恢復中"
        case ("zh-Hant", .statusDegraded):
            return "伺服器部分恢復"
        case ("zh-Hant", .statusFailed):
            return "伺服器啟動失敗"
        case ("zh-Hant", .statusStopped):
            return "伺服器已停止"

        case ("ja", .chat):
            return "チャット"
        case ("ja", .dashboard):
            return "ダッシュボード"
        case ("ja", .stop):
            return "サーバー停止"
        case ("ja", .start):
            return "サーバー開始"
        case ("ja", .restart):
            return "サーバー再起動"
        case ("ja", .updates):
            return "アップデート確認..."
        case ("ja", .configurationRecovery):
            return "設定を復旧..."
        case ("ja", .quit):
            return "終了"
        case ("ja", .statusRunning):
            return "サーバー: 実行中"
        case ("ja", .statusStarting):
            return "サーバー: 起動中"
        case ("ja", .statusStopping):
            return "サーバー: 停止中"
        case ("ja", .statusRecovering):
            return "サーバー: 復旧中"
        case ("ja", .statusDegraded):
            return "サーバー: 一部復旧"
        case ("ja", .statusFailed):
            return "サーバー: 失敗"
        case ("ja", .statusStopped):
            return "サーバー: 停止中"

        case ("ko", .chat):
            return "채팅"
        case ("ko", .dashboard):
            return "대시보드"
        case ("ko", .stop):
            return "서버 정지"
        case ("ko", .start):
            return "서버 시작"
        case ("ko", .restart):
            return "서버 재시작"
        case ("ko", .updates):
            return "업데이트 확인..."
        case ("ko", .configurationRecovery):
            return "설정 복구..."
        case ("ko", .quit):
            return "종료"
        case ("ko", .statusRunning):
            return "서버: 실행 중"
        case ("ko", .statusStarting):
            return "서버: 시작 중"
        case ("ko", .statusStopping):
            return "서버: 정지 중"
        case ("ko", .statusRecovering):
            return "서버: 복구 중"
        case ("ko", .statusDegraded):
            return "서버: 부분 복구"
        case ("ko", .statusFailed):
            return "서버: 실패"
        case ("ko", .statusStopped):
            return "서버: 정지됨"

        default:
            return englishText(key)
        }
    }

    nonisolated static func normalizedLanguage(_ language: String) -> String {
        switch language.trimmingCharacters(in: .whitespacesAndNewlines) {
        case "zh", "zh-Hans":
            return "zh"
        case "zh-Hant":
            return "zh-Hant"
        case "ja":
            return "ja"
        case "ko":
            return "ko"
        default:
            return "en"
        }
    }

    nonisolated private static func englishText(_ key: MenuTextKey) -> String {
        switch key {
        case .chat:
            return "Chat"
        case .dashboard:
            return "Dashboard"
        case .stop:
            return "Stop Server"
        case .start:
            return "Start Server"
        case .restart:
            return "Restart Server"
        case .updates:
            return "Check for Updates..."
        case .configurationRecovery:
            return "Configuration Recovery..."
        case .quit:
            return "Quit"
        case .statusRunning:
            return "Server: Running"
        case .statusStarting:
            return "Server: Starting"
        case .statusStopping:
            return "Server: Stopping"
        case .statusRecovering:
            return "Server: Recovering"
        case .statusDegraded:
            return "Server: Partially Recovered"
        case .statusFailed:
            return "Server: Failed"
        case .statusStopped:
            return "Server: Stopped"
        }
    }

    nonisolated private static func firstNonEmpty(_ values: String?...) -> String? {
        for value in values {
            if let trimmed = trimmedNonEmpty(value) {
                return trimmed
            }
        }
        return nil
    }

    nonisolated private static func trimmedNonEmpty(_ value: String?) -> String? {
        guard let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return nil
        }
        return trimmed
    }

    private static func item(
        _ title: String,
        _ action: Selector,
        _ keyEquivalent: String,
        target: AnyObject?,
        symbol: String
    ) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: keyEquivalent)
        item.target = target
        item.image = symbolImage(symbol)
        return item
    }

    private static func symbolImage(_ name: String, color: NSColor? = nil) -> NSImage? {
        guard let image = NSImage(systemSymbolName: name, accessibilityDescription: nil) else {
            return nil
        }
        guard let color else {
            return image
        }
        let configuration = NSImage.SymbolConfiguration(hierarchicalColor: color)
        return image.withSymbolConfiguration(configuration)
    }
}

private enum MenuTextKey {
    case chat
    case dashboard
    case stop
    case start
    case restart
    case updates
    case configurationRecovery
    case quit
    case statusRunning
    case statusStarting
    case statusStopping
    case statusRecovering
    case statusDegraded
    case statusFailed
    case statusStopped
}
