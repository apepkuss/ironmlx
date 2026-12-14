import Foundation

/// A `/v1/responses` body plus how many history turns were left out to fit
/// the context window.
struct ChatRequest {
    let body: [String: Any]
    /// Number of `ChatTurn`s (user and assistant messages) left out, oldest first.
    let droppedTurnCount: Int
    /// Text estimate of the sent input before calibration, compared with the
    /// server's tokenized count to calibrate later estimates.
    var estimatedInputTokens: Int = 0
}

/// Builds the stateless streaming request for one reply. The whole history is
/// sent each time (`store: false`); when history plus the output budget does
/// not fit, whole exchanges are dropped from the oldest, never the last user
/// message. The output budget is at most half the context window, so history
/// still fits when the configured output reaches the context size.
///
/// Lengths are estimated without a tokenizer, so a last user message that
/// seems too long keeps its full output budget: the server counts the real
/// tokens, limits the output to the remaining context, and rejects only what
/// cannot fit, with the exact budget for the retry.
enum ChatRequestBuilder {
    /// Output budget when the model has no configured `max_output_tokens`.
    /// Thinking and the answer share it, so thinking gets more.
    static let defaultOutputTokens = 4096
    static let defaultThinkingOutputTokens = 8192
    /// Rough input cost without a tokenizer: one token per 4 ASCII
    /// characters other than digits, one per digit and one per other
    /// character, plus a flat cost per image. Across the Qwen, Gemma,
    /// Inkling, GLM and MiniCPM tokenizers this lands within about 0.75–1.2
    /// of the real count for code, English, Chinese and numeric text; the
    /// server's counts calibrate it per model (`tokenScale`).
    static let asciiCharactersPerToken = 4
    static let tokensPerImage = 1024

    static func build(
        conversation: ChatConversation,
        modelID: String,
        reasoning: ReasoningChoice,
        capability: BackendModelReasoning?,
        contextWindow: Int,
        configuredMaxOutputTokens: Int?,
        minimumDroppedTurns: Int = 0,
        tokenScale: Double = 1,
        loadAttachment: (String) -> Data? = { _ in nil }
    ) -> ChatRequest {
        let thinking = capability != nil && reasoning != .off
        let configuredOutput = configuredMaxOutputTokens.flatMap { $0 > 0 ? $0 : nil }
            ?? (thinking ? defaultThinkingOutputTokens : defaultOutputTokens)
        let desiredOutput = min(configuredOutput, max(1, contextWindow / 2))

        let turns = conversation.turns
        var messages = turns.indices.compactMap { index in
            isAnswered(index, in: turns) ? message(for: turns[index], at: index, loadAttachment: loadAttachment) : nil
        }
        // Once trimming starts, everything before the first kept message is
        // gone, including unanswered questions that were never sent.
        var trimmed = false
        func droppedTurns() -> Int { trimmed ? messages.first?.turnIndex ?? turns.count : 0 }
        func rawInputTokens() -> Int { messages.reduce(0) { $0 + $1.tokens } }
        func inputTokens() -> Int { Int((Double(rawInputTokens()) * tokenScale).rounded(.up)) }
        while let exchange = oldestExchangeLength(in: messages),
              droppedTurns() < minimumDroppedTurns || inputTokens() + desiredOutput > contextWindow {
            messages.removeFirst(exchange)
            trimmed = true
        }
        let dropped = droppedTurns()

        // Only the last user message is left when it still does not fit; the
        // estimate can be far off, so the server decides (see the type note).
        let maxOutput = desiredOutput
        var body: [String: Any] = [
            "model": modelID,
            "input": messages.map(\.item),
            "stream": true,
            "store": false,
            "max_output_tokens": maxOutput,
        ]
        // Only models with a native reasoning channel accept `reasoning`; the
        // server treats a missing value as thinking off.
        if capability != nil {
            body["reasoning"] = ["effort": effort(for: reasoning)]
        }
        return ChatRequest(body: body, droppedTurnCount: dropped, estimatedInputTokens: rawInputTokens())
    }

    static func effort(for choice: ReasoningChoice) -> String {
        switch choice {
        case .off: "none"
        case .on: "medium"
        case .minimal: "minimal"
        case .low: "low"
        case .medium: "medium"
        case .high: "high"
        case .xhigh: "xhigh"
        case .max: "max"
        }
    }

    static func estimatedTokens(text: String, imageCount: Int) -> Int {
        var ascii = 0
        var other = 0
        for scalar in text.unicodeScalars {
            if scalar.isASCII, !("0"..."9").contains(scalar) {
                ascii += 1
            } else {
                other += 1
            }
        }
        return (ascii + asciiCharactersPerToken - 1) / asciiCharactersPerToken + other + imageCount * tokensPerImage
    }

    static func mediaType(forAttachment name: String) -> String {
        switch (name as NSString).pathExtension.lowercased() {
        case "png": "image/png"
        case "gif": "image/gif"
        case "webp": "image/webp"
        case "heic": "image/heic"
        default: "image/jpeg"
        }
    }

    private struct Message {
        var role: ChatRole
        var item: [String: Any]
        var tokens: Int
        /// Position of the source turn in the conversation.
        var turnIndex: Int
    }

    /// Keeps user and assistant strictly alternating, which some chat
    /// templates require: a user turn is sent only when a non-empty reply
    /// follows it, or when it is the message being answered. Unanswered
    /// questions (failed, or stopped before any text) and empty replies are
    /// left out.
    private static func isAnswered(_ index: Int, in turns: [ChatTurn]) -> Bool {
        let turn = turns[index]
        switch turn.role {
        case .user:
            guard index + 1 < turns.count else { return true }
            let next = turns[index + 1]
            return next.role == .assistant && !next.text.isEmpty
        case .assistant:
            return !turn.text.isEmpty && index > 0 && turns[index - 1].role == .user
        }
    }

    private static func message(for turn: ChatTurn, at index: Int, loadAttachment: (String) -> Data?) -> Message? {
        switch turn.role {
        case .user:
            var parts: [[String: Any]] = []
            var images = 0
            for name in turn.attachments {
                guard let data = loadAttachment(name) else { continue }
                parts.append([
                    "type": "input_image",
                    "image_url": "data:\(mediaType(forAttachment: name));base64,\(data.base64EncodedString())",
                ])
                images += 1
            }
            parts.append(["type": "input_text", "text": turn.text])
            return Message(
                role: .user,
                item: ["type": "message", "role": "user", "content": parts],
                tokens: estimatedTokens(text: turn.text, imageCount: images),
                turnIndex: index
            )
        case .assistant:
            return Message(
                role: .assistant,
                item: ["type": "message", "role": "assistant", "content": [["type": "output_text", "text": turn.text]]],
                tokens: estimatedTokens(text: turn.text, imageCount: 0),
                turnIndex: index
            )
        }
    }

    /// Length of the oldest exchange (a user message and the replies before
    /// the next user message), or nil when only the last user message is left.
    private static func oldestExchangeLength(in messages: [Message]) -> Int? {
        guard let lastUser = messages.lastIndex(where: { $0.role == .user }), lastUser > 0 else { return nil }
        let nextUser = messages.indices.dropFirst().first { messages[$0].role == .user } ?? lastUser
        return nextUser
    }
}
