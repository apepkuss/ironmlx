use clap::ValueEnum;

use ironmlx_lm::core::cache::turboquant_kv::TurboQuantKVBits;
use ironmlx_lm::core::residency::KvPrecision;
use ironmlx_runtime::core::scheduler_autotune::SchedulerKvQuantization;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum KvQuantArg {
    None,
    Turbo3,
    Turbo4,
    #[value(name = "k3v4")]
    K3V4,
    /// Qwen4 MoE's attention keys and values as 8-bit rows, its default.
    Int8,
    /// Qwen4 MoE's attention keys and values at 16 bits instead.
    Bf16,
}

impl KvQuantArg {
    pub(crate) fn cli_value(self) -> &'static str {
        match self {
            KvQuantArg::None => "none",
            KvQuantArg::Turbo3 => "turbo3",
            KvQuantArg::Turbo4 => "turbo4",
            KvQuantArg::K3V4 => "k3v4",
            KvQuantArg::Int8 => "int8",
            KvQuantArg::Bf16 => "bf16",
        }
    }

    pub(crate) fn profile_context(self) -> SchedulerKvQuantization {
        match self {
            KvQuantArg::None => SchedulerKvQuantization::None,
            KvQuantArg::Turbo3 => SchedulerKvQuantization::Turbo3,
            KvQuantArg::Turbo4 => SchedulerKvQuantization::Turbo4,
            KvQuantArg::K3V4 => SchedulerKvQuantization::K3V4,
            // Not a TurboQuant format: profiles keep the BF16 KV context.
            KvQuantArg::Int8 | KvQuantArg::Bf16 => SchedulerKvQuantization::None,
        }
    }

    pub(crate) fn turboquant_bits(self) -> Option<TurboQuantKVBits> {
        match self {
            KvQuantArg::None | KvQuantArg::Int8 | KvQuantArg::Bf16 => None,
            KvQuantArg::Turbo3 => Some(TurboQuantKVBits::K3V3),
            KvQuantArg::Turbo4 => Some(TurboQuantKVBits::K4V4),
            KvQuantArg::K3V4 => Some(TurboQuantKVBits::K3V4),
        }
    }

    /// The K/V precision this value asks of a model that offers a choice;
    /// `None` leaves it to the load.
    pub(crate) fn kv_precision(self) -> Option<KvPrecision> {
        match self {
            KvQuantArg::Int8 => Some(KvPrecision::Int8),
            KvQuantArg::Bf16 => Some(KvPrecision::Bf16),
            _ => None,
        }
    }

    /// Whether the start asks for 8-bit rows, which only Qwen4 MoE has.
    pub(crate) fn packed_int8(self) -> bool {
        self == KvQuantArg::Int8
    }
}
