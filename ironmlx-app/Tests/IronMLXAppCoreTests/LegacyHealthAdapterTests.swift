import Foundation
import Testing

@testable import IronMLXAppCore

@Test func healthzMapsToDashboardHealthShape() throws {
    let healthz = """
    {
      "status": "healthy",
      "mode": "app_daemon",
      "models": [{
        "id": "mlx-community/DiffusionGemma-MXFP4",
        "model": "mlx-community/DiffusionGemma-MXFP4",
        "path": "/models/diffusion-gemma",
        "architecture": "diffusion_gemma",
        "runtime_kind": "block_diffusion",
        "supports_streaming": true,
        "supports_vision": true,
        "supports_mtp": false,
        "supports_prompt_lookup": false,
        "supports_speculative_decoding": false,
        "supports_kv_cache": false,
        "supported_sampling_parameters": ["max_tokens", "temperature", "seed"],
        "runtime_state": "loaded",
        "scheduler": "serial_block_diffusion",
        "active_requests": 1,
        "queued_requests": 2,
        "queue_capacity": 8,
        "usage": {
          "cumulative_tokens": 42,
          "input_tokens": 30,
          "output_tokens": 12,
          "performance": {
            "window_seconds": 60,
            "completed_requests": 0,
            "prefill_tokens_per_second": null,
            "decode_tokens_per_second": null,
            "ttft_ms": null
          }
        },
        "default": true,
        "max_position_embeddings": 32768,
        "pinned": true,
        "mtp_enabled": false,
        "prompt_lookup_enabled": false
      }],
      "uptime_secs": 42,
      "model": {
        "name": "Qwen3",
        "max_position_embeddings": 32768
      },
      "scheduler": {
        "b_max": 1,
        "b_active": 0,
        "b_queued": 0,
        "queue_max": 32,
        "admission_queue_full_count": 0,
        "memory_budget_exceeded_count": 0
      },
      "memory": {
        "total_ram_bytes": 68719476736,
        "free_ram_bytes": 34359738368,
        "kv_cache_active_bytes": 1048576,
        "kv_cache_soft_limit_bytes": 2097152,
        "kv_cache_logical_cap_tokens": 262144,
        "kv_cache_resident_cap_tokens": 1024,
        "kv_cache_budget_policy": "active_kv_offload",
        "mlx_total_bytes": 51539607552,
        "mlx_max_recommended_bytes": 38654705664,
        "mlx_active_bytes": 1073741824,
        "mlx_cache_bytes": 536870912,
        "mlx_peak_bytes": 2147483648,
        "mlx_memory_limit_bytes": 8589934592
      },
      "active_kv_offload": {
        "enabled": true,
        "status": "active",
        "active": true,
        "degraded": false,
        "mode": "request_residency_v1",
        "storage_dir": "/tmp/ironmlx-active-kv",
        "resident_pages": 2,
        "offloaded_pages": 3,
        "loading_pages": 0,
        "dirty_pages": 1,
        "parked_requests": 1,
        "offloaded_bytes": 1048576,
        "swap_out_count": 4,
        "swap_in_count": 2,
        "swap_error_count": 0,
        "last_swap_out_us": 123,
        "last_swap_in_us": 456,
        "supported_cache_kinds": ["full_attention_dense"],
        "not_applicable_cache_kinds": ["gated_delta_linear"]
      },
      "device_name": "Apple M3 Max",
      "version": "0.0.1"
    }
    """.data(using: .utf8)!

    let snapshot = try JSONDecoder().decode(HealthzSnapshot.self, from: healthz)
    let legacy = LegacyHealthAdapter(statusNow: Date(timeIntervalSince1970: 1_700_000_000))
        .legacyStatus(from: snapshot)

    #expect(legacy.startedAt == 1_699_999_958)
    #expect(legacy.model == "Qwen3")
    #expect(legacy.memory.activeMB == 1024)
    #expect(legacy.memory.cacheMB == 512)
    #expect(legacy.memory.peakMB == 2048)
    #expect(legacy.memory.totalMB == 49152)
    #expect(legacy.memory.maxMB == 36864)
    #expect(snapshot.memory.kvCacheLogicalCapTokens == 262144)
    #expect(snapshot.memory.kvCacheResidentCapTokens == 1024)
    #expect(snapshot.memory.kvCacheBudgetPolicy == "active_kv_offload")
    #expect(legacy.activeKvOffload.enabled == true)
    #expect(legacy.runtimeModels.first?.capabilities.runtimeKind == "block_diffusion")
    #expect(legacy.runtimeModels.first?.scheduler == "serial_block_diffusion")
    #expect(legacy.runtimeModels.first?.activeRequests == 1)
    #expect(legacy.runtimeModels.first?.queuedRequests == 2)
    #expect(legacy.runtimeModels.first?.queueCapacity == 8)
    #expect(legacy.runtimeModels.first?.usage.cumulativeTokens == 42)
    #expect(legacy.runtimeModels.first?.usage.prefixCache == nil)
    #expect(legacy.runtimeModels.first?.activeKvOffload == nil)
    #expect(legacy.activeKvOffload.parkedRequests == 1)
    #expect(legacy.activeKvOffload.swapOutCount == 4)
    #expect(legacy.deviceName == "Apple M3 Max")
    #expect(snapshot.prefixPersistence == nil) // older backend remains compatible
    let persistence: [String: Any] = [
        "scope": "process", "profile": ["tier": "conservative", "budget_bytes": 536870912, "max_jobs": 1, "chunk_bytes": 8388608],
        "pending_jobs": 1, "reserved_peak_bytes": 1000, "frozen_bytes": 400,
        "queued_total": 2, "committed_total": 1, "skipped_total": 0, "cancelled_total": 0, "failed_total": 0,
        "hot_memory_hits": 3, "pending_snapshot_hits": 4, "ssd_hits": 5,
        "last_status": "queued", "last_reason": "", "last_mode": "auto", "last_model": "flash", "throttled": false,
    ]
    var withPersistence = snapshot
    withPersistence.prefixPersistence = try JSONDecoder().decode(PrefixPersistenceInfo.self, from: JSONSerialization.data(withJSONObject: persistence))
    let bridged = LegacyHealthAdapter(statusNow: Date()).legacyStatus(from: withPersistence)
    #expect(bridged.prefixPersistence?.pendingJobs == 1)
    #expect(bridged.prefixPersistence?.committedTotal == 1)
    #expect(bridged.prefixPersistence?.pendingSnapshotHits == 4)
    let encoded = try #require(JSONSerialization.jsonObject(with: JSONEncoder().encode(bridged)) as? [String: Any])
    #expect((encoded["prefix_persistence"] as? [String: Any])?["last_status"] as? String == "queued")


    var dflash2Snapshot = snapshot
    dflash2Snapshot.models = []
    dflash2Snapshot.model = HealthzSnapshot.ModelInfo(
        name: "mlx-community/Qwen3.8-27B-4bit",
        maxPositionEmbeddings: 262144
    )
    dflash2Snapshot.dflash2 = HealthzSnapshot.DFlash2Info(
        enabled: true,
        checkpointBlockSize: 8,
        blockSize: 4,
        maxDraftTokens: 3,
        draftBudgetChanges: 5,
        currentDraftBudget: 2,
        draftQuantizationBits: 4,
        requests: 3,
        windows: 30,
        draftedTokens: 120,
        acceptedDraftTokens: 90,
        rollbackCount: 2,
        tensorBatchWindows: 12,
        tensorBatchDivergentSplits: 2,
        tensorBatchGroupsCreated: 3,
        tensorBatchWidthLimit: 4,
        tensorBatchMaxWidth: 4,
        sampledRequests: 1,
        exactSamplingWindows: 10,
        exactAcceptanceDraws: 40,
        exactResidualCorrections: 1,
        exactBonusSamples: 8,
        samplingUs: 500,
        latestGenerationTPS: 49.2,
        latestAcceptanceRate: 0.75,
        peakMemoryBytes: 20_000_000_000,
        prefixCacheEnabled: true,
        prefixCacheMaxBytes: 8_589_934_592,
        prefixCacheEntries: 2,
        prefixCacheBytes: 1_500_000_000,
        prefixCacheHits: 4,
        prefixCacheMisses: 1,
        prefixCacheSaves: 3,
        prefixCacheEvictions: 1,
        prefixCacheHitTokens: 16_384,
        runtimeUsage: BackendModelRuntimeUsage(
            cumulativeTokens: 1_024,
            inputTokens: 768,
            outputTokens: 256,
            prefixCache: BackendPrefixCacheUsage(hitTokens: 512, eligibleTokens: 700),
            performance: BackendModelRuntimePerformance(
                windowSeconds: 60,
                completedRequests: 2,
                liveDecodeTokensPerSecond: 31.5,
                prefillTokensPerSecond: 640.25,
                decodeTokensPerSecond: 52.75,
                sessionDecodeTokensPerSecond: 49.5,
                ttftMs: 125.25
            )
        )
    )

    let dflash2Legacy = LegacyHealthAdapter(statusNow: Date(timeIntervalSince1970: 1_700_000_000))
        .legacyStatus(from: dflash2Snapshot)
    let dflash2Model = try #require(dflash2Legacy.runtimeModels.first)
    #expect(dflash2Legacy.dflash2?.enabled == true)
    #expect(dflash2Legacy.dflash2?.checkpointBlockSize == 8)
    #expect(dflash2Legacy.dflash2?.maxDraftTokens == 3)
    #expect(dflash2Legacy.dflash2?.draftBudgetChanges == 5)
    #expect(dflash2Legacy.dflash2?.currentDraftBudget == 2)
    #expect(dflash2Model.id == "mlx-community/Qwen3.8-27B-4bit")
    #expect(dflash2Model.dflash2?.latestGenerationTPS == 49.2)
    #expect(dflash2Model.scheduler == "dflash2")
    // A single-actor server has no loaded-model list. Chat must follow
    // the served target even when its vision encoder is still cold.
    #expect(!dflash2Model.capabilities.supportsVision)
    var wire = try #require(JSONSerialization.jsonObject(with: JSONEncoder().encode(dflash2Snapshot)) as? [String: Any])
    var info = try #require(wire["dflash2"] as? [String: Any])
    for supported in [true, false] {
        info["supports_vision"] = supported
        wire["dflash2"] = info
        let data = try JSONSerialization.data(withJSONObject: wire)
        let decoded = try JSONDecoder().decode(HealthzSnapshot.self, from: data)
        let served = try #require(LegacyHealthAdapter().legacyStatus(from: decoded).runtimeModels.first)
        #expect(served.capabilities.supportsVision == supported)
    }
    // The exclusive DFlash2 server never applies a scheduler profile.
    #expect(dflash2Model.schedulerProfile == "default")
    #expect(dflash2Model.usage.cumulativeTokens == 1_024)
    #expect(dflash2Model.usage.prefixCache?.hitTokens == 512)
    #expect(dflash2Model.usage.performance.completedRequests == 2)
    #expect(dflash2Model.usage.performance.liveDecodeTokensPerSecond == 31.5)
    #expect(dflash2Model.usage.performance.prefillTokensPerSecond == 640.25)
    #expect(dflash2Model.usage.performance.decodeTokensPerSecond == 52.75)
    #expect(dflash2Model.usage.performance.sessionDecodeTokensPerSecond == 49.5)
    #expect(dflash2Model.usage.performance.ttftMs == 125.25)
}

@Test func dashboardStatusPagePollsHealthAtAFixedCadenceAndChartsBackendHistory() throws {
    let testFile = URL(fileURLWithPath: #filePath)
    let packageRoot = testFile
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    let htmlURL = packageRoot
        .appendingPathComponent("Sources/IronMLXAppCore/Resources/dashboard2.html")
    let html = try String(contentsOf: htmlURL, encoding: .utf8)

    #expect(html.contains("const STATUS_POLL_MS = 2000;"))
    #expect(!html.contains("GPU_ACTIVE_POLL_MS"))
    #expect(!html.contains("data-gpu-window"))
    #expect(html.contains("const STATUS_WINDOW_TIERS = { '10m': '5s', '1h': '30s', '24h': '5m' };"))
    #expect(html.contains("data-trend-window=\"10m\""))
    #expect(html.contains("data-trend-window=\"1h\""))
    #expect(html.contains("data-trend-window=\"24h\""))
    #expect(html.contains("apiFetch(STATUS_FETCH_PATHS[kind])"))
    #expect(html.contains("window.__HEALTH_PENDING__"))
}

@Test func dashboardStatusPageRendersPerModelActiveKVStateAndIncidentActions() throws {
    let testFile = URL(fileURLWithPath: #filePath)
    let packageRoot = testFile
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    let htmlURL = packageRoot
        .appendingPathComponent("Sources/IronMLXAppCore/Resources/dashboard2.html")
    let html = try String(contentsOf: htmlURL, encoding: .utf8)

    #expect(!html.contains("id=\"stat-active-kv\""))
    #expect(html.contains("data-i18n=\"active_kv_offload\""))
    #expect(html.contains("cfg-active-kv-offload"))
    #expect(html.contains("const activeKv = model.active_kv_offload"))
    #expect(html.contains("runtime_active_kv_idle"))
    #expect(html.contains("runtime_active_kv_active"))
    #expect(html.contains("runtime_active_kv_degraded"))
    #expect(html.contains("formatVersionBytes(activeKv.offloaded_bytes)"))
    #expect(html.contains("id = 'active-kv-error-banner'"))
    #expect(html.contains(#"navigateTo(\'settings\')"#))
    #expect(html.contains(#"navigateTo(\'logs\')"#))
    #expect(html.contains("dismissActiveKvIncident()"))
    #expect(!html.contains("updateActiveKvStatus("))
}

@Test func dashboardEndpointCardShowsSecurityStatusWithoutBindAddress() throws {
    let testFile = URL(fileURLWithPath: #filePath)
    let packageRoot = testFile
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    let htmlURL = packageRoot
        .appendingPathComponent("Sources/IronMLXAppCore/Resources/dashboard2.html")
    let html = try String(contentsOf: htmlURL, encoding: .utf8)

    #expect(html.contains("authentication_status"))
    #expect(html.contains("authentication_status_api_key"))
    #expect(html.contains("endpoint_address"))
    #expect(html.contains("认证状态"))
    #expect(html.contains("端点地址"))
    #expect(html.contains("data.network_mode === 'lan'"))
    #expect(html.contains("data.authentication === 'api_key'"))
    #expect(html.contains("data.endpoint_address, true"))
    #expect(html.contains("hint.textContent = summary"))
    #expect(!html.contains("endpoints_listen"))
    #expect(!html.contains("listen_addresses"))
    #expect(!html.contains("Agent endpoint"))
    #expect(!html.contains("Agent 端点"))
}

@Test func dashboardActiveKVHelpIsAQuestionMarkThatNamesDFlash2() throws {
    let testFile = URL(fileURLWithPath: #filePath)
    let packageRoot = testFile
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    let htmlURL = packageRoot
        .appendingPathComponent("Sources/IronMLXAppCore/Resources/dashboard2.html")
    let html = try String(contentsOf: htmlURL, encoding: .utf8)

    #expect(html.contains(#"<button type="button" class="profile-help-trigger" id="active-kv-help-trigger" aria-describedby="active-kv-help-tooltip" aria-label="Active KV offload help">?</button>"#))
    #expect(!html.contains("profile-help-trigger warning"))
    #expect(html.contains(#"data-i18n="active_kv_offload_help_not_applicable""#))
    #expect(html.contains("不适用：Qwen3.8-Flash-Next 以外的 DFlash2 模型、MTP 推测解码缓存。"))
    #expect(!html.contains("active_kv_offload_help_trigger"))
    #expect(!html.contains("active_kv_offload_help_applicable"))
}

@Test func dashboardActiveKVHelpTooltipUsesFixedPanelForLongCopy() throws {
    let testFile = URL(fileURLWithPath: #filePath)
    let packageRoot = testFile
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    let htmlURL = packageRoot
        .appendingPathComponent("Sources/IronMLXAppCore/Resources/dashboard2.html")
    let html = try String(contentsOf: htmlURL, encoding: .utf8)

    #expect(html.contains(#"class="profile-help profile-help-fixed""#))
    #expect(html.contains(#"class="profile-help-tooltip profile-help-tooltip-fixed" id="active-kv-help-tooltip""#))
    #expect(html.contains("""
  .profile-help-tooltip-fixed {
    position: fixed;
    top: var(--profile-tooltip-top, 16px);
    left: var(--profile-tooltip-left, 50vw);
    width: min(340px, calc(100vw - 32px));
    max-height: calc(100vh - 32px);
    overflow-y: auto;
    transform: translate(-50%, -4px);
  }
"""))
    #expect(html.contains("function setupFixedTooltips()"))
    #expect(html.contains("setupFixedTooltips();"))
}

@Test func dflash2HealthDecodesM5ProfileStatus() throws {
    let json = Data(
        #"{"installed":true,"mode":"auto","status":"active","architecture":"applegpu_g17s","settings":[],"prefill_libraries":[]}"#
            .utf8)
    let profile = try JSONDecoder().decode(HealthzSnapshot.M5ProfileInfo.self, from: json)
    #expect(profile.installed)
    #expect(profile.mode == "auto")
    #expect(profile.status == "active")
    #expect(profile.architecture == "applegpu_g17s")
}

@Test func loadedModelSchedulerProfileDecodesAndToleratesOlderBackends() throws {
    let current = #"""
    {"id":"m","model":"m","path":"/models/m","architecture":"llama","default":true,
     "max_position_embeddings":4096,"runtime_kind":"causal","supports_streaming":true,
     "supports_vision":false,"supports_mtp":false,"supports_prompt_lookup":true,
     "supports_speculative_decoding":false,"supports_kv_cache":true,
     "supported_sampling_parameters":["max_tokens"],"runtime_state":"loaded",
     "active_requests":0,"queued_requests":0,"queue_capacity":8,
     "usage":{"cumulative_tokens":0,"input_tokens":0,"output_tokens":0,
              "performance":{"window_seconds":60,"completed_requests":0}},
     "scheduler_profile":"profile"}
    """#
    let decoded = try JSONDecoder().decode(BackendLoadedModelInfo.self, from: Data(current.utf8))
    #expect(decoded.schedulerProfile == "profile")
    let encoded = try #require(String(data: JSONEncoder().encode(decoded), encoding: .utf8))
    #expect(encoded.contains(#""scheduler_profile":"profile""#))

    for value in ["default", "default_settings_mismatch", "a_future_value"] {
        let other = current.replacingOccurrences(of: #""profile"}"#, with: "\"\(value)\"}")
        let model = try JSONDecoder().decode(BackendLoadedModelInfo.self, from: Data(other.utf8))
        #expect(model.schedulerProfile == value)
    }

    let older = current.replacingOccurrences(of: #""scheduler_profile":"profile""#, with: #""unknown_field":1"#)
    let olderDecoded = try JSONDecoder().decode(BackendLoadedModelInfo.self, from: Data(older.utf8))
    #expect(olderDecoded.schedulerProfile == nil)
    let olderEncoded = try #require(String(data: JSONEncoder().encode(olderDecoded), encoding: .utf8))
    #expect(!olderEncoded.contains("scheduler_profile"))
}

@Test func independentAneHealthRoundTripsWithoutDflashMetadata() throws {
    let data=Data("""
    {"mode":"auto","chip":"Apple M5 Max","qualified":true,"available":true,"reason":"eligible","runtime_error":null,"current_model":{"model":"qwen38-27b","reason":"eligible","completed_jobs":64,"live_surface_bytes":103186432},"models":[{"model":"qwen38-27b","reason":"eligible","completed_jobs":64,"live_surface_bytes":103186432}]}
    """.utf8)
    let value=try JSONDecoder().decode(HealthzSnapshot.AneInfo.self,from:data)
    #expect(value.currentModel?.completedJobs==64)
    #expect(value.currentModel?.liveSurfaceBytes==103186432)
    #expect(value.models.first?.model=="qwen38-27b")
    #expect(value.models.first?.reason=="eligible")
    #expect(try JSONDecoder().decode(HealthzSnapshot.AneInfo.self,from:JSONEncoder().encode(value))==value)
    let unavailable=Data("""
    {"mode":"off","chip":"Apple M5 Max","qualified":true,"available":false,"reason":"runtime_unavailable","runtime_error":"ABI probe rejected","models":[]}
    """.utf8)
    #expect(try JSONDecoder().decode(HealthzSnapshot.AneInfo.self,from:unavailable).runtimeError=="ABI probe rejected")
}
