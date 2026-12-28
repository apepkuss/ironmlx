import Foundation

/// One configuration and the weights it describes. Paths are relative to the
/// snapshot. A repository may contain several independent, equally valid pairs.
public struct ModelFileBinding: Codable, Equatable, Sendable {
    public let config: String
    public let weights: [String]
}

enum ModelConfigDiscovery {
    struct Candidate {
        let files: ModelFileBinding
        let config: [String: Any]

        var modelType: String { config["model_type"] as? String ?? "unknown" }
    }

    static func isSeparation(_ type: String) -> Bool {
        ["bandit_v2", "htdemucs", "hdemucs", "demucs"].contains(type.lowercased().replacingOccurrences(of: "-", with: "_"))
    }

    /// An MLX Demucs bag describes its architecture in sub_model_class.
    static func normalized(_ json: [String: Any]) -> [String: Any] {
        guard json["model_type"] == nil,
              let name = json["model_name"] as? String, !name.isEmpty,
              let args = json["kwargs"] as? [String: Any],
              let sources = args["sources"] as? [String], !sources.isEmpty,
              let kind = (json["sub_model_class"] ?? json["model_class"]) as? String,
              let type = ["HTDemucsMLX": "htdemucs", "HDemucsMLX": "hdemucs", "DemucsMLX": "demucs"][kind]
        else { return json }
        var result = json
        result["model_type"] = type
        return result
    }

    private static func isCandidate(_ path: String) -> Bool {
        guard !path.contains("/"), path.hasSuffix(".json"), !path.hasPrefix("."),
              !path.hasSuffix(".index.json") else { return false }
        return !["tokenizer", "generation", "preprocessor", "processor", "feature_extractor",
                 "special_tokens_map", "adapter", "quantization", "chat_template", "scheduler",
                 "model_index", "mlx_config", "model_manifest"].contains {
            path == $0 + ".json" || path == $0 + "_config.json"
        }
    }

    /// Look only at root model descriptions. Never resolve a path from JSON
    /// unless it matches an actual repository entry.
    static func candidates(in directory: URL, inventory: Set<String>,
                           bindings: [ModelFileBinding]? = nil) -> [Candidate] {
        let weights = inventory.filter { !$0.contains("/") && $0.hasSuffix(".safetensors") }
        guard !weights.isEmpty else { return [] }
        let standard = inventory.contains("config.json")
        if bindings == nil && !standard && !inventory.isDisjoint(with: ["model_index.json", "mlx_config.json"]) {
            return []
        }
        let paths = bindings?.map(\.config) ?? (standard ? ["config.json"] : inventory.filter(isCandidate).sorted())
        return paths.compactMap { path -> Candidate? in
            guard inventory.contains(path), isCandidate(path),
                  let url = try? ModelSnapshotVerifier.safeFileURL(path: path, beneath: directory),
                  let size = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 4_194_304,
                  let data = try? Data(contentsOf: url),
                  let raw = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
            let config = normalized(raw)
            guard let type = config["model_type"] as? String, !type.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
            let suffix = path.hasSuffix("_config.json") ? "_config.json" : ".json"
            let stem = String(path.dropLast(suffix.count))
            let modelName = config["model_name"] as? String
            let declared = modelName.map { $0 + ".safetensors" }
            let paired = stem + ".safetensors"
            let choice: String
            if let declared, weights.contains(declared) {
                guard !weights.contains(paired) || paired == declared else { return nil }
                choice = declared
            } else if path == "config.json", weights.contains("model.safetensors") {
                choice = "model.safetensors"
            } else if weights.contains(paired), modelName == nil {
                choice = paired
            } else if weights.count == 1, let only = weights.first, modelName == nil,
                      !path.hasSuffix("_config.json") || only == "model.safetensors" {
                choice = only
            } else {
                return nil
            }
            return Candidate(files: ModelFileBinding(config: path, weights: [choice]), config: config)
        }
    }

    /// A collection has no implicit default variant. Only report a common
    /// architecture when every configuration agrees.
    static func commonType(_ candidates: [Candidate]) -> String {
        let types = Set(candidates.map(\.modelType))
        guard types.count == 1, let type = types.first else { return "unknown" }
        return type
    }
}
