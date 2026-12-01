import Foundation

/// Output budget written into an agent client's model settings, capped by the
/// model's own advertised limit. Reasoning and visible text share it, and a
/// reasoning model's harder coding turns run past 4K tokens, so the budget
/// matches the backend's default advertised limit.
public enum AgentOutputBudget {
    public static let defaultMaxTokens = 16_384
}
