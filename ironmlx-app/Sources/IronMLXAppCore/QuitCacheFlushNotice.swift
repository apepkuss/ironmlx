import AppKit
import SwiftUI

/// Shown at quit only when the backend is still finishing its context-cache
/// writes after a second; most quits never show it. "Quit Now" lets the
/// backend exit without them, which costs a recompute next time, nothing more.
@MainActor
final class QuitCacheFlushNotice {
    private var panel: NSPanel?
    private let language: String
    private let onQuitNow: @MainActor () -> Void

    init(language: String, onQuitNow: @escaping @MainActor () -> Void) {
        self.language = language
        self.onQuitNow = onQuitNow
    }

    func show() {
        guard panel == nil else {
            return
        }
        let view = QuitCacheFlushNoticeView(
            title: QuitCacheFlushText.title.text(for: language),
            detail: QuitCacheFlushText.detail.text(for: language),
            quitNow: QuitCacheFlushText.quitNow.text(for: language),
            onQuitNow: onQuitNow
        )
        let hosting = NSHostingView(rootView: view)
        let size = hosting.fittingSize
        let panel = QuitCacheFlushPanel(contentRect: NSRect(origin: .zero, size: size))
        panel.contentView = hosting
        if let screen = NSScreen.main {
            let visible = screen.visibleFrame
            panel.setFrameOrigin(
                NSPoint(
                    x: visible.midX - size.width / 2,
                    y: visible.maxY - size.height - 16
                )
            )
        }
        panel.orderFrontRegardless()
        self.panel = panel
    }

    func close() {
        panel?.orderOut(nil)
        panel = nil
    }
}

/// Floats above other Apps' windows on every Space without taking focus from
/// them; the button still takes clicks.
private final class QuitCacheFlushPanel: NSPanel {
    init(contentRect: NSRect) {
        super.init(
            contentRect: contentRect,
            styleMask: [.nonactivatingPanel, .borderless],
            backing: .buffered,
            defer: false
        )
        level = .floating
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        hidesOnDeactivate = false
        isReleasedWhenClosed = false
        isOpaque = false
        backgroundColor = .clear
        hasShadow = true
    }

    override var canBecomeKey: Bool {
        true
    }

    override var canBecomeMain: Bool {
        false
    }
}

private struct QuitCacheFlushNoticeView: View {
    let title: String
    let detail: String
    let quitNow: String
    let onQuitNow: @MainActor () -> Void
    @State private var quitting = false

    var body: some View {
        HStack(spacing: 14) {
            ProgressView()
                .controlSize(.small)
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.system(size: 13, weight: .semibold))
                Text(detail)
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            .fixedSize()
            Spacer(minLength: 12)
            Button(quitNow) {
                quitting = true
                onQuitNow()
            }
            .controlSize(.small)
            .disabled(quitting)
        }
        .padding(.leading, 18)
        .padding(.trailing, 14)
        .padding(.vertical, 12)
        .frame(minWidth: 400)
        .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 16))
    }
}

enum QuitCacheFlushText: CaseIterable {
    case title
    case detail
    case quitNow

    func text(for language: String) -> String {
        let t = translations
        switch MenuBarMenuBuilder.normalizedLanguage(language) {
        case "zh": return t.zh
        case "zh-Hant": return t.zhHant
        case "ja": return t.ja
        case "ko": return t.ko
        default: return t.en
        }
    }

    private var translations: (en: String, zh: String, zhHant: String, ja: String, ko: String) {
        switch self {
        case .title:
            (
                "Saving context cache…", "正在保存上下文缓存…", "正在儲存上下文快取…",
                "コンテキストキャッシュを保存中…", "컨텍스트 캐시 저장 중…"
            )
        case .detail:
            (
                "Your next session can reuse it. Usually a few seconds.",
                "下次可直接复用，通常几秒内完成", "下次可直接重複使用，通常幾秒內完成",
                "次回すぐに再利用できます。通常は数秒で終わります",
                "다음에 바로 재사용할 수 있습니다. 보통 몇 초면 끝납니다"
            )
        case .quitNow:
            ("Quit Now", "立即退出", "立即結束", "今すぐ終了", "지금 종료")
        }
    }
}
