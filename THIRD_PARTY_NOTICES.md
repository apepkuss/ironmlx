# IronMLX Third-Party Notices

This engineering inventory describes third-party software and assets included in
the Apple Silicon macOS Release product. It is generated from the locked Rust
dependency graph, pinned native and Swift inputs, and reviewed bundled
third-party assets. It is not legal advice or approval to distribute the
product.

## Native dependencies

| Component | Revision | License | License text | Source |
|---|---|---|---|---|
| fmt | `12.1.0` | MIT | `THIRD_PARTY_LICENSES/native-fmt-mit.txt` | https://github.com/fmtlib/fmt.git |
| gguflib | `8fa6eb65236618e28fd7710a0fba565f7faa1848` | MIT | `THIRD_PARTY_LICENSES/native-gguflib-mit.txt` | https://github.com/antirez/gguf-tools.git |
| metal-cpp | `metal-cpp_26.zip` | Apache-2.0 | `THIRD_PARTY_LICENSES/native-metal-cpp-apache-2.0.txt` | https://developer.apple.com/metal/cpp/ |
| MLX C++ with bundled JACCL | `67e2cb19325ce6a2b19738eeaaf01115b0b64bcd` | MIT | `THIRD_PARTY_LICENSES/native-mlx-mit.txt` | https://github.com/apepkuss/mlx.git |
| MLX Metal kernel headers (vendored, IronMLX fork) | `ab6328fa3685511ba575ce05d78c540ebd352309` | MIT | `THIRD_PARTY_LICENSES/native-mlx-kernel-headers-fork-mit.txt` | https://github.com/apepkuss/mlx.git |
| MLX Metal kernel headers (vendored, upstream v0.32.3) | `64ea011cb65f14d9ce2737e60db9a4ae91ed7441` | MIT | `THIRD_PARTY_LICENSES/native-mlx-kernel-headers-v0.32.3-mit.txt` | https://github.com/ml-explore/mlx.git |
| MLX-VLM GDN prefill reference kernel (vendored) | `ff788e98d82f6a931992a6a8ee0e74c7a7e6925e` | MIT | `THIRD_PARTY_LICENSES/native-mlx-vlm-mit.txt` | https://github.com/Blaizzy/mlx-vlm.git |
| MLX-VLM QSA reference kernel (vendored) | `ff788e98d82f6a931992a6a8ee0e74c7a7e6925e` | MIT | `THIRD_PARTY_LICENSES/native-mlx-vlm-mit.txt` | https://github.com/Blaizzy/mlx-vlm.git |
| nlohmann/json | `3.11.3` | MIT | `THIRD_PARTY_LICENSES/native-nlohmann-json-mit.txt` | https://github.com/nlohmann/json.git |

The MLX entry identifies the non-official IronMLX fork and its exact
revision. Bundled JACCL sources are part of that checkout and are covered
by the checkout's MLX license file. The MLX Metal kernel header entries
are vendored copies (`mlx-sys/shaders/vendor`) compiled into the
embedded prefill kernel libraries; each file is verified against the
listed MLX revision.

## Rust dependencies

Scope: `ironmlx` and `iron-bench` Release binaries for
`aarch64-apple-darwin`, default features, locked dependency graphs,
development dependencies excluded, build dependencies retained.

| Crate | Version | License expression | License text | Source |
|---|---|---|---|---|
| adler2 | 2.0.1 | 0BSD OR MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/oyvindln/adler2 |
| aead | 0.5.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-949ab7b3e7140fee.txt` | https://github.com/RustCrypto/traits |
| aes | 0.8.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-f7e8ab639afef155.txt` | https://github.com/RustCrypto/block-ciphers |
| ahash | 0.8.12 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-0444c6991eead682.txt` | https://github.com/tkaitchuck/ahash |
| aho-corasick | 1.1.4 | Unlicense OR MIT | `THIRD_PARTY_LICENSES/rust-license-0f96a83840e146e4.txt` | https://github.com/BurntSushi/aho-corasick |
| allocator-api2 | 0.2.21 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/zakarumych/allocator-api2 |
| anstream | 1.0.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6efb0476a1cc0850.txt` | https://github.com/rust-cli/anstyle.git |
| anstyle | 1.0.14 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6efb0476a1cc0850.txt` | https://github.com/rust-cli/anstyle.git |
| anstyle-parse | 1.0.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6efb0476a1cc0850.txt` | https://github.com/rust-cli/anstyle.git |
| anstyle-query | 1.1.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6efb0476a1cc0850.txt` | https://github.com/rust-cli/anstyle.git |
| anyhow | 1.0.104 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/anyhow |
| arc-swap | 1.9.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-ff3f1cd12af8866d.txt` | https://github.com/vorner/arc-swap |
| arrayvec | 0.7.8 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-4da95ec4ecb65b73.txt` | https://github.com/bluss/arrayvec |
| asn1-rs | 0.6.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-a5c61b93b6ee1d10.txt` | https://github.com/rusticata/asn1-rs.git |
| asn1-rs-derive | 0.5.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-a5c61b93b6ee1d10.txt` | https://github.com/rusticata/asn1-rs.git |
| asn1-rs-impl | 0.2.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/rusticata/asn1-rs.git |
| async-broadcast | 0.7.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-24e5860bf589d850.txt` | https://github.com/smol-rs/async-broadcast |
| async-channel | 2.5.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/async-channel |
| async-task | 4.7.1 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/async-task |
| async-trait | 0.1.91 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/async-trait |
| atomic-waker | 1.1.2 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/atomic-waker |
| autocfg | 1.5.1 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-27995d58ad5c1145.txt` | https://github.com/cuviper/autocfg |
| axum | 0.7.9 | MIT | `THIRD_PARTY_LICENSES/rust-license-c14b6ed9d732322a.txt` | https://github.com/tokio-rs/axum |
| axum-core | 0.4.5 | MIT | `THIRD_PARTY_LICENSES/rust-license-ab25eee08e7b6d20.txt` | https://github.com/tokio-rs/axum |
| axum-macros | 0.4.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-ab25eee08e7b6d20.txt` | https://github.com/tokio-rs/axum |
| axum-server | 0.7.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-ab743bd126625ce5.txt` | https://github.com/programatik29/axum-server |
| base64 | 0.13.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-0dd882e53de11566.txt` | https://github.com/marshallpierce/rust-base64 |
| base64 | 0.22.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-0dd882e53de11566.txt` | https://github.com/marshallpierce/rust-base64 |
| base64 | 0.23.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-ab499c75a0f0da8e.txt` | https://github.com/marshallpierce/rust-base64 |
| bimap | 0.6.3 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/billyrieger/bimap-rs/ |
| bit-set | 0.8.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-f51ac2c59a222f74.txt` | https://github.com/contain-rs/bit-set |
| bit-vec | 0.8.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-f51ac2c59a222f74.txt` | https://github.com/contain-rs/bit-vec |
| bitflags | 1.3.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/bitflags/bitflags |
| bitflags | 2.13.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/bitflags/bitflags |
| block-buffer | 0.10.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-d5c22aa3118d240e.txt` | https://github.com/RustCrypto/utils |
| blocking | 1.6.2 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/blocking |
| borrow-or-share | 0.2.4 | MIT-0 | `THIRD_PARTY_LICENSES/rust-license-fdef904ef5d29e4d.txt` | https://github.com/yescallop/borrow-or-share |
| bstr | 1.13.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6b7374c39a57e57f.txt` | https://github.com/BurntSushi/bstr |
| bytecheck | 0.8.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-744ba853c063f56a.txt` | https://github.com/rkyv/bytecheck |
| bytecheck_derive | 0.8.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-fd8fd6dd623c97a3.txt` | https://github.com/rkyv/bytecheck |
| bytecount | 0.6.9 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-a5dea80c1f383cb5.txt` | https://github.com/llogiq/bytecount |
| bytemuck | 1.25.2 | Zlib OR Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-9df9ba60a11af705.txt` | https://github.com/Lokathor/bytemuck |
| bytemuck_derive | 1.11.0 | Zlib OR Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-9df9ba60a11af705.txt` | https://github.com/Lokathor/bytemuck |
| byteorder | 1.5.0 | Unlicense OR MIT | `THIRD_PARTY_LICENSES/rust-license-0f96a83840e146e4.txt` | https://github.com/BurntSushi/byteorder |
| byteorder-lite | 0.1.0 | Unlicense OR MIT | `THIRD_PARTY_LICENSES/rust-license-0f96a83840e146e4.txt` | https://github.com/image-rs/byteorder-lite |
| bytes | 1.12.1 | MIT | `THIRD_PARTY_LICENSES/rust-license-45f522cacecb1023.txt` | https://github.com/tokio-rs/bytes |
| cc | 1.4.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-378f5840b258e277.txt` | https://github.com/rust-lang/cc-rs |
| ccm | 0.5.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-904801faf3f18503.txt` | https://github.com/RustCrypto/AEADs/tree/master/ccm |
| cfg-if | 1.0.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-378f5840b258e277.txt` | https://github.com/rust-lang/cfg-if |
| cfg_aliases | 0.2.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-31b94860253d8ec7.txt` | https://github.com/katharostech/cfg_aliases |
| chacha20 | 0.10.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b8c6939380a400f5.txt` | https://github.com/RustCrypto/stream-ciphers |
| cipher | 0.4.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-5c7bd92d1f096f12.txt` | https://github.com/RustCrypto/traits |
| clap | 4.6.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6efb0476a1cc0850.txt` | https://github.com/clap-rs/clap |
| clap_builder | 4.6.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6efb0476a1cc0850.txt` | https://github.com/clap-rs/clap |
| clap_derive | 4.6.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6efb0476a1cc0850.txt` | https://github.com/clap-rs/clap |
| clap_lex | 1.1.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6efb0476a1cc0850.txt` | https://github.com/clap-rs/clap |
| cmake | 0.1.58 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-378f5840b258e277.txt` | https://github.com/rust-lang/cmake-rs |
| codespan-reporting | 0.13.1 | Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-50e6751797c50ded.txt` | https://github.com/brendanzab/codespan |
| colorchoice | 1.0.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6efb0476a1cc0850.txt` | https://github.com/rust-cli/anstyle.git |
| concurrent-queue | 2.5.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/concurrent-queue |
| console | 0.15.11 | MIT | `THIRD_PARTY_LICENSES/rust-license-3e1de3c527ab2512.txt` | https://github.com/console-rs/console |
| core-foundation | 0.9.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-62065228e42caebc.txt` | https://github.com/servo/core-foundation-rs |
| core-foundation-sys | 0.8.7 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-62065228e42caebc.txt` | https://github.com/servo/core-foundation-rs |
| cpufeatures | 0.2.17 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-ae9baa7beea91027.txt` | https://github.com/RustCrypto/utils |
| crc | 3.4.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-3488679340a49ecc.txt` | https://github.com/mrhooray/crc-rs.git |
| crc-catalog | 2.5.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-5ef8fcfb6cccec8f.txt` | https://github.com/akhilles/crc-catalog.git |
| crc32c | 0.6.8 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/zowens/crc32c |
| crc32fast | 1.5.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-61d383b05b87d78f.txt` | https://github.com/srijs/rust-crc32fast |
| crossbeam-deque | 0.8.7 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-5734ed989dfca1f6.txt` | https://github.com/crossbeam-rs/crossbeam |
| crossbeam-epoch | 0.9.20 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-5734ed989dfca1f6.txt` | https://github.com/crossbeam-rs/crossbeam |
| crossbeam-utils | 0.8.22 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-5734ed989dfca1f6.txt` | https://github.com/crossbeam-rs/crossbeam |
| crypto-common | 0.1.7 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-3521672491a34794.txt` | https://github.com/RustCrypto/traits |
| ctr | 0.9.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-63af4bea227c94d0.txt` | https://github.com/RustCrypto/block-modes |
| cxx | 1.0.198 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/cxx |
| cxx-build | 1.0.198 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/cxx |
| cxxbridge-flags | 1.0.198 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/cxx |
| cxxbridge-macro | 1.0.198 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/cxx |
| darling | 0.20.11 | MIT | `THIRD_PARTY_LICENSES/rust-license-8ea93490d74a5a1b.txt` | https://github.com/TedDriggs/darling |
| darling_core | 0.20.11 | MIT | `THIRD_PARTY_LICENSES/rust-license-8ea93490d74a5a1b.txt` | https://github.com/TedDriggs/darling |
| darling_macro | 0.20.11 | MIT | `THIRD_PARTY_LICENSES/rust-license-8ea93490d74a5a1b.txt` | https://github.com/TedDriggs/darling |
| data-encoding | 2.10.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-b68ad1a3367b8254.txt` | https://github.com/ia0/data-encoding |
| der-parser | 9.0.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-a5c61b93b6ee1d10.txt` | https://github.com/rusticata/der-parser.git |
| deranged | 0.5.9 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-231c837c45eb53f1.txt` | https://github.com/jhpratt/deranged |
| derive_builder | 0.20.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-8c9612877aacfa1b.txt` | https://github.com/colin-kiegel/rust-derive-builder |
| derive_builder_core | 0.20.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-8c9612877aacfa1b.txt` | https://github.com/colin-kiegel/rust-derive-builder |
| derive_builder_macro | 0.20.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-8c9612877aacfa1b.txt` | https://github.com/colin-kiegel/rust-derive-builder |
| derivre | 0.3.12 | MIT | `THIRD_PARTY_LICENSES/rust-license-3d4ada4e04d153d7.txt` | https://github.com/microsoft/derivre |
| digest | 0.10.7 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-9e0dfd2dd4173a53.txt` | https://github.com/RustCrypto/traits |
| dirs | 6.0.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6a2e0ade09a7d5f8.txt` | https://github.com/soc/dirs-rs |
| dirs-sys | 0.5.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6a2e0ade09a7d5f8.txt` | https://github.com/dirs-dev/dirs-sys-rs |
| displaydoc | 0.2.7 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/yaahc/displaydoc |
| earshot | 1.2.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/pykeio/earshot |
| either | 1.17.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-7576269ea71f767b.txt` | https://github.com/rayon-rs/either |
| email_address | 0.2.9 | MIT | `THIRD_PARTY_LICENSES/rust-license-39712155836e5c10.txt` | https://github.com/johnstonskj/rust-email_address.git |
| encoding_rs | 0.8.35 | (Apache-2.0 OR MIT) AND BSD-3-Clause | `THIRD_PARTY_LICENSES/rust-license-3fa4ca83dcc92378.txt`<br>`THIRD_PARTY_LICENSES/rust-license-838118388fe5c2e7.txt` | https://github.com/hsivonen/encoding_rs |
| equivalent | 1.0.2 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-7365cc8878a1d7ce.txt` | https://github.com/indexmap-rs/equivalent |
| errno | 0.3.14 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-8764a597675778dd.txt` | https://github.com/lambda-fairy/rust-errno |
| esaxx-rs | 0.1.10 | Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-50e6751797c50ded.txt` | https://github.com/Narsil/esaxx-rs |
| event-listener | 5.4.2 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/event-listener |
| event-listener-strategy | 0.5.4 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/event-listener-strategy |
| fancy-regex | 0.17.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-3bc70e239e912727.txt` | https://github.com/fancy-regex/fancy-regex |
| fancy-regex | 0.19.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-3bc70e239e912727.txt` | https://github.com/fancy-regex/fancy-regex |
| fastrand | 2.5.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/fastrand |
| fdeflate | 0.3.7 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-c77a4cf9da729987.txt` | https://github.com/image-rs/fdeflate |
| find-msvc-tools | 0.1.9 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-378f5840b258e277.txt` | https://github.com/rust-lang/cc-rs |
| flate2 | 1.1.9 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-025436edff4cfcdd.txt` | https://github.com/rust-lang/flate2-rs |
| fluent-uri | 0.3.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-e699bec719875d8e.txt` | https://github.com/yescallop/fluent-uri-rs |
| fluent-uri | 0.4.1 | MIT | `THIRD_PARTY_LICENSES/rust-license-e699bec719875d8e.txt` | https://github.com/yescallop/fluent-uri-rs |
| fnv | 1.0.7 | Apache-2.0  OR  MIT | `THIRD_PARTY_LICENSES/rust-license-65fdb6c76cd61612.txt` | https://github.com/servo/rust-fnv |
| foldhash | 0.2.0 | Zlib | `THIRD_PARTY_LICENSES/rust-license-1d4c38d56650edc2.txt` | https://github.com/orlp/foldhash |
| form_urlencoded | 1.2.3 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-20c7855c364d57ea.txt` | https://github.com/servo/rust-url |
| fraction | 0.17.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/dnsl48/fraction.git |
| fs-err | 3.3.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/andrewhickman/fs-err |
| futures | 0.3.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6652c868f35dfe5e.txt` | https://github.com/rust-lang/futures-rs |
| futures-channel | 0.3.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6652c868f35dfe5e.txt` | https://github.com/rust-lang/futures-rs |
| futures-core | 0.3.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6652c868f35dfe5e.txt` | https://github.com/rust-lang/futures-rs |
| futures-executor | 0.3.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6652c868f35dfe5e.txt` | https://github.com/rust-lang/futures-rs |
| futures-io | 0.3.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6652c868f35dfe5e.txt` | https://github.com/rust-lang/futures-rs |
| futures-lite | 2.6.1 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/futures-lite |
| futures-macro | 0.3.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6652c868f35dfe5e.txt` | https://github.com/rust-lang/futures-rs |
| futures-sink | 0.3.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6652c868f35dfe5e.txt` | https://github.com/rust-lang/futures-rs |
| futures-task | 0.3.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6652c868f35dfe5e.txt` | https://github.com/rust-lang/futures-rs |
| futures-util | 0.3.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6652c868f35dfe5e.txt` | https://github.com/rust-lang/futures-rs |
| generic-array | 0.14.7 | MIT | `THIRD_PARTY_LICENSES/rust-license-eb69613e00e596e1.txt` | https://github.com/fizyk20/generic-array.git |
| generic-array | 1.4.5 | MIT | `THIRD_PARTY_LICENSES/rust-license-eb69613e00e596e1.txt` | https://github.com/fizyk20/generic-array.git |
| getrandom | 0.2.17 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-42fa16951ce7f24b.txt` | https://github.com/rust-random/getrandom |
| getrandom | 0.3.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-29e9fe5074bd27e0.txt` | https://github.com/rust-random/getrandom |
| getrandom | 0.4.3 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-523a42c25d245dde.txt` | https://github.com/rust-random/getrandom |
| h2 | 0.4.16 | MIT | `THIRD_PARTY_LICENSES/rust-license-b21623012e6c453d.txt` | https://github.com/hyperium/h2 |
| half | 2.7.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-508a77d2e7b51d98.txt` | https://github.com/VoidStarKat/half-rs |
| hashbrown | 0.17.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-ff8f68cb076caf8c.txt` | https://github.com/rust-lang/hashbrown |
| heck | 0.5.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-7b63ecd5f1902af1.txt` | https://github.com/withoutboats/heck |
| hex | 0.4.3 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-f7bdb3426d045cd5.txt` | https://github.com/KokaKiwi/rust-hex |
| hf-hub | 0.4.3 | Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-50e6751797c50ded.txt` | https://github.com/huggingface/hf-hub |
| hmac | 0.12.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-9e0dfd2dd4173a53.txt` | https://github.com/RustCrypto/MACs |
| http | 1.5.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-dc91f8200e4b2a1f.txt` | https://github.com/hyperium/http |
| http-body | 1.1.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-248378d0a3383c17.txt` | https://github.com/hyperium/http-body |
| http-body-util | 0.1.4 | MIT | `THIRD_PARTY_LICENSES/rust-license-248378d0a3383c17.txt` | https://github.com/hyperium/http-body |
| httparse | 1.10.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-1626f2c950cee975.txt` | https://github.com/seanmonstar/httparse |
| httpdate | 1.0.3 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-934887691e05d69d.txt` | https://github.com/pyfisch/httpdate |
| hyper | 1.11.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-2d01890414494742.txt` | https://github.com/hyperium/hyper |
| hyper-rustls | 0.27.9 | Apache-2.0 OR ISC OR MIT | `THIRD_PARTY_LICENSES/rust-license-709e3175b4212f7b.txt` | https://github.com/rustls/hyper-rustls |
| hyper-util | 0.1.20 | MIT | `THIRD_PARTY_LICENSES/rust-license-9e0a97848ea543ae.txt` | https://github.com/hyperium/hyper-util |
| icu_collections | 2.2.0 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| icu_locale_core | 2.2.0 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| icu_normalizer | 2.2.0 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| icu_normalizer_data | 2.2.0 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| icu_properties | 2.2.0 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| icu_properties_data | 2.2.0 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| icu_provider | 2.2.0 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| ident_case | 1.0.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-508a77d2e7b51d98.txt` | https://github.com/TedDriggs/ident_case |
| idna | 1.1.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b38f11f6096706e6.txt` | https://github.com/servo/rust-url/ |
| idna_adapter | 1.2.2 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-8b43ce8accd61e9d.txt` | https://github.com/hsivonen/idna_adapter |
| image | 0.25.10 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-c77a4cf9da729987.txt` | https://github.com/image-rs/image |
| image-webp | 0.2.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-c77a4cf9da729987.txt` | https://github.com/image-rs/image-webp |
| indexmap | 2.14.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-ecc269ef87fd38a1.txt` | https://github.com/indexmap-rs/indexmap |
| indicatif | 0.17.11 | MIT | `THIRD_PARTY_LICENSES/rust-license-3e1de3c527ab2512.txt` | https://github.com/console-rs/indicatif |
| inout | 0.1.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-304b898acad7f02e.txt` | https://github.com/RustCrypto/utils |
| ipnet | 2.12.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-47dc9ff29128ddfb.txt` | https://github.com/krisprice/ipnet |
| is_terminal_polyfill | 1.70.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6efb0476a1cc0850.txt` | https://github.com/polyfill-rs/is_terminal_polyfill |
| itertools | 0.11.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-7576269ea71f767b.txt` | https://github.com/rust-itertools/itertools |
| itertools | 0.12.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-7576269ea71f767b.txt` | https://github.com/rust-itertools/itertools |
| itertools | 0.14.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-7576269ea71f767b.txt` | https://github.com/rust-itertools/itertools |
| itoa | 1.0.18 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/itoa |
| jobserver | 0.1.35 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-378f5840b258e277.txt` | https://github.com/rust-lang/jobserver-rs |
| jsonschema | 0.60.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-117829c3ca21efb1.txt` | https://github.com/Stranger6667/jsonschema |
| jsonschema-regex | 0.60.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/Stranger6667/jsonschema |
| jsonschema-value | 0.60.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/Stranger6667/jsonschema |
| lazy_static | 1.5.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-0621878e61f0d0fd.txt` | https://github.com/rust-lang-nursery/lazy-static.rs |
| libc | 0.2.189 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-123a331b5dbf04c3.txt` | https://github.com/rust-lang/libc |
| link-cplusplus | 1.0.12 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/link-cplusplus |
| litemap | 0.8.2 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| llguidance | 1.7.6 | MIT | `THIRD_PARTY_LICENSES/rust-license-3d4ada4e04d153d7.txt` | https://github.com/guidance-ai/llguidance |
| lock_api | 0.4.14 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-c9a75f18b9ab2927.txt` | https://github.com/Amanieu/parking_lot |
| log | 0.4.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-lang/log |
| macro_rules_attribute | 0.2.3 | Apache-2.0 OR MIT OR Zlib | `THIRD_PARTY_LICENSES/rust-license-603fb27ef3266ea5.txt` | https://github.com/danielhenrymantilla/macro_rules_attribute-rs |
| macro_rules_attribute-proc_macro | 0.2.3 | Apache-2.0 OR MIT OR Zlib | `THIRD_PARTY_LICENSES/rust-license-603fb27ef3266ea5.txt` | https://github.com/danielhenrymantilla/macro_rules_attribute-rs |
| matchers | 0.2.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-a47129d738752a6a.txt` | https://github.com/hawkw/matchers |
| matchit | 0.7.3 | MIT AND BSD-3-Clause | `THIRD_PARTY_LICENSES/rust-license-162ce11ad71338d0.txt`<br>`THIRD_PARTY_LICENSES/rust-license-de701d0618d694fe.txt` | https://github.com/ibraheemdev/matchit |
| md-5 | 0.10.6 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b4eb00df6e2a4d22.txt` | https://github.com/RustCrypto/hashes |
| mecab-sys | 0.1.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/naughie/lita-tokenizers |
| memchr | 2.8.3 | Unlicense OR MIT | `THIRD_PARTY_LICENSES/rust-license-0f96a83840e146e4.txt` | https://github.com/BurntSushi/memchr |
| memo-map | 0.3.3 | Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-143368af9701a24e.txt` | https://github.com/mitsuhiko/memo-map |
| memoffset | 0.9.1 | MIT | `THIRD_PARTY_LICENSES/rust-license-eb69eece7d469c69.txt` | https://github.com/Gilnaa/memoffset |
| micromap | 0.3.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-9387c2d197e2370a.txt` | https://github.com/yegor256/micromap |
| mime | 0.3.17 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-8b87502eddb2d7fa.txt` | https://github.com/hyperium/mime |
| mime_guess | 2.0.5 | MIT | `THIRD_PARTY_LICENSES/rust-license-14373973f98d640e.txt` | https://github.com/abonander/mime_guess |
| minijinja | 2.21.0 | Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-143368af9701a24e.txt` | https://github.com/mitsuhiko/minijinja |
| minimal-lexical | 0.2.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/Alexhuszagh/minimal-lexical |
| miniz_oxide | 0.8.9 | MIT OR Zlib OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-799e9ca9d179295e.txt` | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| mio | 1.2.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-07919255c7e04793.txt` | https://github.com/tokio-rs/mio |
| monostate | 0.1.18 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/monostate |
| monostate-impl | 0.1.18 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/monostate |
| moxcms | 0.8.1 | BSD-3-Clause OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-eefdaaf8f4ef07e9.txt` | https://github.com/awxkee/moxcms.git |
| multer | 3.1.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-cfb47b4c5832e5a2.txt` | https://github.com/rwf2/multer |
| munge | 0.4.7 | MIT | `THIRD_PARTY_LICENSES/rust-license-36255ffb717f2681.txt` | https://github.com/djkoloski/munge |
| munge_macro | 0.4.7 | MIT | `THIRD_PARTY_LICENSES/rust-license-36255ffb717f2681.txt` | https://github.com/djkoloski/munge |
| nix | 0.31.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-66e3ee1fa7f909ad.txt` | https://github.com/nix-rust/nix |
| nom | 7.1.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-4dbda04344456f09.txt` | https://github.com/Geal/nom |
| nu-ansi-term | 0.50.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-cfdb7491dfa8800a.txt` | https://github.com/nushell/nu-ansi-term |
| num | 0.4.3 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-num/num |
| num-bigint | 0.4.8 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-num/num-bigint |
| num-cmp | 0.1.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/lifthrasiir/num-cmp |
| num-complex | 0.4.6 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-num/num-complex |
| num-conv | 0.2.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-e2e245f2b566d0bf.txt` | https://github.com/jhpratt/num-conv |
| num-integer | 0.1.47 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-num/num-integer |
| num-iter | 0.1.46 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-num/num-iter |
| num-rational | 0.4.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-num/num-rational |
| num-traits | 0.2.19 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-num/num-traits |
| num_cpus | 1.17.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-1626f2c950cee975.txt` | https://github.com/seanmonstar/num_cpus |
| number_prefix | 0.4.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/ogham/rust-number-prefix |
| oid-registry | 0.7.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-a5c61b93b6ee1d10.txt` | https://github.com/rusticata/oid-registry.git |
| once_cell | 1.21.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/matklad/once_cell |
| onig | 6.5.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-e9c1238c5beb73c6.txt` | https://github.com/iwillspeak/rust-onig |
| onig_sys | 69.9.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-71f321038b088358.txt` | https://github.com/rust-onig/rust-onig |
| option-ext | 0.2.0 | MPL-2.0 | `THIRD_PARTY_LICENSES/rust-license-66a3107d5ad6a058.txt` | https://github.com/soc/option-ext.git |
| opus | 0.4.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6b3b465fa6907534.txt` | https://github.com/SpaceManiac/opus-rs |
| opusic-sys | 0.7.5 | BSD-3-Clause | `THIRD_PARTY_LICENSES/rust-license-868478b984f4fdaf.txt` | https://github.com/DoumanAsh/opusic-sys |
| ordered-float | 5.5.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-f7715d38a3fa1b4a.txt` | https://github.com/reem/rust-ordered-float |
| outref | 0.5.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-21e65a2d9564db9e.txt` | https://github.com/Nugine/outref |
| parking | 2.2.1 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/parking |
| parking_lot | 0.12.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-c9a75f18b9ab2927.txt` | https://github.com/Amanieu/parking_lot |
| parking_lot_core | 0.9.12 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-c9a75f18b9ab2927.txt` | https://github.com/Amanieu/parking_lot |
| paste | 1.0.15 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/paste |
| pastey | 0.2.3 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/as1100k/pastey |
| pem | 3.0.6 | MIT | `THIRD_PARTY_LICENSES/rust-license-b7c76ff4466a3aeb.txt` | https://github.com/jcreekmore/pem-rs.git |
| pem | 4.0.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-b7c76ff4466a3aeb.txt` | https://github.com/jcreekmore/pem-rs.git |
| percent-encoding | 2.3.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b38f11f6096706e6.txt` | https://github.com/servo/rust-url/ |
| pin-project-lite | 0.2.17 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/taiki-e/pin-project-lite |
| piper | 0.2.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/smol-rs/piper |
| pkg-config | 0.3.33 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-378f5840b258e277.txt` | https://github.com/rust-lang/pkg-config-rs |
| png | 0.18.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-eaf40297c75da471.txt` | https://github.com/image-rs/image-png |
| portable-atomic | 1.14.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/taiki-e/portable-atomic |
| potential_utf | 0.1.5 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| powerfmt | 0.2.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-070dbc7dda03a292.txt` | https://github.com/jhpratt/powerfmt |
| ppv-lite86 | 0.2.21 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-4cada0bd02ea3692.txt` | https://github.com/cryptocorrosion/cryptocorrosion |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/proc-macro2 |
| ptr_meta | 0.3.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-635111a955495b5d.txt` | https://github.com/rkyv/ptr_meta |
| ptr_meta_derive | 0.3.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-635111a955495b5d.txt` | https://github.com/rkyv/ptr_meta |
| pxfm | 0.1.30 | BSD-3-Clause OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-eefdaaf8f4ef07e9.txt` | https://github.com/awxkee/pxfm |
| quick-error | 2.0.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-058f01fe181608d0.txt` | http://github.com/tailhook/quick-error |
| quinn-udp | 0.6.3 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-4b2d0aca6789fa39.txt` | https://github.com/quinn-rs/quinn |
| quote | 1.0.47 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/quote |
| rancor | 0.1.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-744ba853c063f56a.txt` | https://github.com/rkyv/rancor |
| rand | 0.10.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-209fbbe0ad52d923.txt` | https://github.com/rust-random/rand |
| rand | 0.8.7 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-209fbbe0ad52d923.txt` | https://github.com/rust-random/rand |
| rand | 0.9.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-209fbbe0ad52d923.txt` | https://github.com/rust-random/rand |
| rand_chacha | 0.3.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-209fbbe0ad52d923.txt` | https://github.com/rust-random/rand |
| rand_chacha | 0.9.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-209fbbe0ad52d923.txt` | https://github.com/rust-random/rand |
| rand_core | 0.10.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-8b6e9feec03e7c9a.txt` | https://github.com/rust-random/rand_core |
| rand_core | 0.6.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-209fbbe0ad52d923.txt` | https://github.com/rust-random/rand |
| rand_core | 0.9.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-209fbbe0ad52d923.txt` | https://github.com/rust-random/rand |
| rayon | 1.12.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-0621878e61f0d0fd.txt` | https://github.com/rayon-rs/rayon |
| rayon-cond | 0.3.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-27995d58ad5c1145.txt` | https://github.com/cuviper/rayon-cond |
| rayon-core | 1.13.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-0621878e61f0d0fd.txt` | https://github.com/rayon-rs/rayon |
| rcgen | 0.14.10 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/rustls/rcgen |
| ref-cast | 1.0.26 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/ref-cast |
| ref-cast-impl | 1.0.26 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/ref-cast |
| referencing | 0.29.1 | MIT | `THIRD_PARTY_LICENSES/rust-license-a573f030c2ae7eab.txt` | https://github.com/Stranger6667/jsonschema |
| referencing | 0.60.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-117829c3ca21efb1.txt` | https://github.com/Stranger6667/jsonschema |
| regex | 1.13.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-lang/regex |
| regex-automata | 0.4.16 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-lang/regex |
| regex-syntax | 0.8.11 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-6485b8ed310d3f03.txt` | https://github.com/rust-lang/regex |
| rend | 0.5.4 | MIT | `THIRD_PARTY_LICENSES/rust-license-635111a955495b5d.txt` | https://github.com/djkoloski/rend |
| reqwest | 0.12.28 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-34f17d9067385431.txt` | https://github.com/seanmonstar/reqwest |
| ring | 0.17.14 | Apache-2.0 AND ISC | `THIRD_PARTY_LICENSES/rust-license-143368af9701a24e.txt`<br>`THIRD_PARTY_LICENSES/rust-license-f025ccfb7dfb6bdf.txt` | https://github.com/briansmith/ring |
| rkyv | 0.8.18 | MIT | `THIRD_PARTY_LICENSES/rust-license-635111a955495b5d.txt` | https://github.com/rkyv/rkyv |
| rkyv_derive | 0.8.18 | MIT | `THIRD_PARTY_LICENSES/rust-license-635111a955495b5d.txt` | https://github.com/rkyv/rkyv |
| rtc | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-56cc6c08157f4faf.txt` | https://github.com/webrtc-rs/rtc |
| rtc-crypto | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-datachannel | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-dtls | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-ice | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-interceptor | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-mdns | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-media | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-rtcp | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-rtp | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-sctp | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-sdp | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-shared | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-srtp | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-stun | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rtc-turn | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/webrtc-rs/rtc |
| rustc-hash | 2.1.3 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/rust-lang/rustc-hash |
| rustc_version | 0.4.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-c9a75f18b9ab2927.txt` | https://github.com/djc/rustc-version-rs |
| rustfst | 1.3.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/Garvys/rustfst |
| rusticata-macros | 4.1.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-a5c61b93b6ee1d10.txt` | https://github.com/rusticata/rusticata-macros.git |
| rustix | 1.1.4 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/bytecodealliance/rustix |
| rustls | 0.23.46 | Apache-2.0 OR ISC OR MIT | `THIRD_PARTY_LICENSES/rust-license-709e3175b4212f7b.txt` | https://github.com/rustls/rustls |
| rustls-pemfile | 2.2.0 | Apache-2.0 OR ISC OR MIT | `THIRD_PARTY_LICENSES/rust-license-709e3175b4212f7b.txt` | https://github.com/rustls/pemfile |
| rustls-pki-types | 1.15.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-9117d922e6671255.txt` | https://github.com/rustls/pki-types |
| rustls-webpki | 0.103.16 | ISC | `THIRD_PARTY_LICENSES/rust-license-5b698ca13897be3a.txt` | https://github.com/rustls/webpki |
| rustversion | 1.0.23 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/rustversion |
| ryu | 1.0.23 | Apache-2.0 OR BSL-1.0 | `THIRD_PARTY_LICENSES/rust-license-074e6e32c86a4c0e.txt` | https://github.com/dtolnay/ryu |
| sansio | 1.0.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-56cc6c08157f4faf.txt` | https://github.com/webrtc-rs/sansio |
| scopeguard | 1.2.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-fb77f0a9c53e473a.txt` | https://github.com/bluss/scopeguard |
| scratch | 1.0.9 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/scratch |
| semver | 1.0.28 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/semver |
| serde | 1.0.229 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/serde-rs/serde |
| serde_core | 1.0.229 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/serde-rs/serde |
| serde_derive | 1.0.229 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/serde-rs/serde |
| serde_json | 1.0.157 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/serde-rs/json |
| serde_path_to_error | 0.1.20 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/path-to-error |
| serde_urlencoded | 0.7.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b9eb266294324f67.txt` | https://github.com/nox/serde_urlencoded |
| sha1 | 0.10.7 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b4eb00df6e2a4d22.txt` | https://github.com/RustCrypto/hashes |
| sha2 | 0.10.9 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b4eb00df6e2a4d22.txt` | https://github.com/RustCrypto/hashes |
| sha2-asm | 0.6.4 | MIT | `THIRD_PARTY_LICENSES/rust-license-85010e75aef5bdcd.txt` | https://github.com/RustCrypto/asm-hashes |
| sharded-slab | 0.1.7 | MIT | `THIRD_PARTY_LICENSES/rust-license-eafbfa606bc005ed.txt` | https://github.com/hawkw/sharded-slab |
| shlex | 2.0.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-4455bf75a9115410.txt` | https://github.com/comex/rust-shlex |
| simd-adler32 | 0.3.10 | MIT | `THIRD_PARTY_LICENSES/rust-license-42a35170233e83e1.txt` | https://github.com/mcountryman/simd-adler32 |
| simdutf8 | 0.1.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-508a77d2e7b51d98.txt` | https://github.com/rusticstuff/simdutf8 |
| slab | 0.4.12 | MIT | `THIRD_PARTY_LICENSES/rust-license-8ce0830173fdac60.txt` | https://github.com/tokio-rs/slab |
| smallvec | 1.15.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-0b28172679e0009b.txt` | https://github.com/servo/rust-smallvec |
| socket2 | 0.6.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-378f5840b258e277.txt` | https://github.com/rust-lang/socket2 |
| spin | 0.9.9 | MIT | `THIRD_PARTY_LICENSES/rust-license-58545fed1565e42d.txt` | https://github.com/mvdnes/spin-rs.git |
| spm_precompiled | 0.1.4 | Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-50e6751797c50ded.txt` | https://github.com/huggingface/spm_precompiled |
| stable_deref_trait | 1.2.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-3c125f249fc6fb19.txt` | https://github.com/storyyeller/stable_deref_trait |
| strsim | 0.11.1 | MIT | `THIRD_PARTY_LICENSES/rust-license-1e697ce8d21401fb.txt` | https://github.com/rapidfuzz/strsim-rs |
| strum | 0.28.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-8bce3b45e49ecd14.txt` | https://github.com/Peternator7/strum |
| strum_macros | 0.28.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-8bce3b45e49ecd14.txt` | https://github.com/Peternator7/strum |
| substring | 1.4.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-106653ff1a44c315.txt` | https://github.com/Anders429/substring |
| subtle | 2.6.1 | BSD-3-Clause | `THIRD_PARTY_LICENSES/rust-license-cc0332a88c2ea21d.txt` | https://github.com/dalek-cryptography/subtle |
| superslice | 1.0.0 | Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-50e6751797c50ded.txt` | https://github.com/alkis/superslice-rs |
| symphonia | 0.5.5 | MPL-2.0 | `THIRD_PARTY_LICENSES/rust-license-66a3107d5ad6a058.txt` | https://github.com/pdeljanov/Symphonia |
| symphonia-bundle-flac | 0.5.5 | MPL-2.0 | `THIRD_PARTY_LICENSES/rust-license-66a3107d5ad6a058.txt` | https://github.com/pdeljanov/Symphonia |
| symphonia-bundle-mp3 | 0.5.5 | MPL-2.0 | `THIRD_PARTY_LICENSES/rust-license-66a3107d5ad6a058.txt` | https://github.com/pdeljanov/Symphonia |
| symphonia-core | 0.5.5 | MPL-2.0 | `THIRD_PARTY_LICENSES/rust-license-66a3107d5ad6a058.txt` | https://github.com/pdeljanov/Symphonia |
| symphonia-metadata | 0.5.5 | MPL-2.0 | `THIRD_PARTY_LICENSES/rust-license-66a3107d5ad6a058.txt` | https://github.com/pdeljanov/Symphonia |
| symphonia-utils-xiph | 0.5.5 | MPL-2.0 | `THIRD_PARTY_LICENSES/rust-license-66a3107d5ad6a058.txt` | https://github.com/pdeljanov/Symphonia |
| syn | 2.0.119 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/syn |
| syn | 3.0.3 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/syn |
| sync_wrapper | 1.0.2 | Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-074e6e32c86a4c0e.txt` | https://github.com/Actyx/sync_wrapper |
| synstructure | 0.13.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-219920e865eee70b.txt` | https://github.com/mystor/synstructure |
| system-configuration | 0.7.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-000cbb5bea6f2182.txt` | https://github.com/mullvad/system-configuration-rs |
| system-configuration-sys | 0.6.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-000cbb5bea6f2182.txt` | https://github.com/mullvad/system-configuration-rs |
| tempfile | 3.27.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-8b427f5bc5017645.txt` | https://github.com/Stebalien/tempfile |
| termcolor | 1.4.1 | Unlicense OR MIT | `THIRD_PARTY_LICENSES/rust-license-0f96a83840e146e4.txt` | https://github.com/BurntSushi/termcolor |
| thiserror | 1.0.69 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/thiserror |
| thiserror | 2.0.19 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/thiserror |
| thiserror-impl | 1.0.69 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/thiserror |
| thiserror-impl | 2.0.19 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/thiserror |
| thread_local | 1.1.10 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-c9a75f18b9ab2927.txt` | https://github.com/Amanieu/thread_local-rs |
| tiktoken-rs | 0.12.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/zurawiki/tiktoken-rs |
| time | 0.3.55 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-2537228d9a1b44a5.txt` | https://github.com/time-rs/time |
| time-core | 0.1.9 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-2537228d9a1b44a5.txt` | https://github.com/time-rs/time |
| time-macros | 0.2.32 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-2537228d9a1b44a5.txt` | https://github.com/time-rs/time |
| tinystr | 0.8.3 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| tokenizers | 0.20.4 | Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-50e6751797c50ded.txt` | https://github.com/huggingface/tokenizers |
| tokio | 1.53.1 | MIT | `THIRD_PARTY_LICENSES/rust-license-253cd04c6714889d.txt` | https://github.com/tokio-rs/tokio |
| tokio-macros | 2.7.2 | MIT | `THIRD_PARTY_LICENSES/rust-license-0b83dc40cba89b99.txt` | https://github.com/tokio-rs/tokio |
| tokio-rustls | 0.26.4 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-e20fa2b8e0a2565f.txt` | https://github.com/rustls/tokio-rustls |
| tokio-stream | 0.1.19 | MIT | `THIRD_PARTY_LICENSES/rust-license-253cd04c6714889d.txt` | https://github.com/tokio-rs/tokio |
| tokio-tungstenite | 0.24.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-fdd55e2b2da854b0.txt` | https://github.com/snapview/tokio-tungstenite |
| tokio-util | 0.7.19 | MIT | `THIRD_PARTY_LICENSES/rust-license-253cd04c6714889d.txt` | https://github.com/tokio-rs/tokio |
| toktrie | 1.7.6 | MIT | `THIRD_PARTY_LICENSES/rust-license-3d4ada4e04d153d7.txt` | https://github.com/guidance-ai/llguidance |
| tower | 0.5.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-4249c8e6c5ebb85f.txt` | https://github.com/tower-rs/tower |
| tower-http | 0.6.11 | MIT | `THIRD_PARTY_LICENSES/rust-license-5049cf464977eff4.txt` | https://github.com/tower-rs/tower-http |
| tower-layer | 0.3.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-4249c8e6c5ebb85f.txt` | https://github.com/tower-rs/tower |
| tower-service | 0.3.3 | MIT | `THIRD_PARTY_LICENSES/rust-license-4249c8e6c5ebb85f.txt` | https://github.com/tower-rs/tower |
| tracing | 0.1.44 | MIT | `THIRD_PARTY_LICENSES/rust-license-898b1ae9821e98da.txt` | https://github.com/tokio-rs/tracing |
| tracing-attributes | 0.1.31 | MIT | `THIRD_PARTY_LICENSES/rust-license-898b1ae9821e98da.txt` | https://github.com/tokio-rs/tracing |
| tracing-core | 0.1.36 | MIT | `THIRD_PARTY_LICENSES/rust-license-898b1ae9821e98da.txt` | https://github.com/tokio-rs/tracing |
| tracing-log | 0.2.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-898b1ae9821e98da.txt` | https://github.com/tokio-rs/tracing |
| tracing-subscriber | 0.3.23 | MIT | `THIRD_PARTY_LICENSES/rust-license-898b1ae9821e98da.txt` | https://github.com/tokio-rs/tracing |
| try-lock | 0.2.5 | MIT | `THIRD_PARTY_LICENSES/rust-license-8b62775bacdfa5ae.txt` | https://github.com/seanmonstar/try-lock |
| tungstenite | 0.24.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-7fea0ee51a4ca5d5.txt` | https://github.com/snapview/tungstenite-rs |
| typenum | 1.20.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-a825bd853ab71619.txt` | https://github.com/paholg/typenum |
| unicase | 2.9.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-2d01890414494742.txt` | https://github.com/seanmonstar/unicase |
| unicode-general-category | 1.1.0 | Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-a8ad31b1c3f40dca.txt` | https://github.com/yeslogic/unicode-general-category |
| unicode-ident | 1.0.24 | (MIT OR Apache-2.0) AND Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt`<br>`THIRD_PARTY_LICENSES/rust-license-f7db81051789b729.txt` | https://github.com/dtolnay/unicode-ident |
| unicode-normalization-alignments | 0.1.12 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-7b63ecd5f1902af1.txt` | https://github.com/n1t0/unicode-normalization |
| unicode-segmentation | 1.13.3 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-7b63ecd5f1902af1.txt` | https://github.com/unicode-rs/unicode-segmentation |
| unicode-width | 0.2.2 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-7b63ecd5f1902af1.txt` | https://github.com/unicode-rs/unicode-width |
| unicode_categories | 0.1.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-98a817e7b85e5fe4.txt` | https://github.com/swgillespie/unicode-categories |
| untrusted | 0.9.0 | ISC | `THIRD_PARTY_LICENSES/rust-license-7abd9b6960dcf7d4.txt` | https://github.com/briansmith/untrusted |
| url | 2.5.9 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b38f11f6096706e6.txt` | https://github.com/servo/rust-url |
| utf-8 | 0.7.6 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/SimonSapin/rust-utf8 |
| utf8_iter | 1.0.4 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-3fa4ca83dcc92378.txt` | https://github.com/hsivonen/utf8_iter |
| utf8parse | 0.2.2 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-e4c9b06fa850cb9b.txt` | https://github.com/alacritty/vte |
| uuid | 1.24.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-436bc5a105d8e57d.txt` | https://github.com/uuid-rs/uuid |
| uuid-simd | 0.8.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/Nugine/simd |
| version_check | 0.9.5 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-b7e650f3fce5c532.txt` | https://github.com/SergioBenitez/version_check |
| vsimd | 0.8.0 | MIT | `THIRD_PARTY_LICENSES/rust-license-b05785f9f18e6716.txt` | https://github.com/Nugine/simd |
| want | 0.3.1 | MIT | `THIRD_PARTY_LICENSES/rust-license-96d741569b18c610.txt` | https://github.com/seanmonstar/want |
| webpki-roots | 1.0.10 | CDLA-Permissive-2.0 | `THIRD_PARTY_LICENSES/rust-license-e271993808fec50a.txt` | https://github.com/rustls/webpki-roots |
| webrtc | 0.21.1 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-56cc6c08157f4faf.txt` | https://github.com/webrtc-rs/webrtc |
| writeable | 0.6.3 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| x509-parser | 0.16.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-a5c61b93b6ee1d10.txt` | https://github.com/rusticata/x509-parser.git |
| yasna | 0.6.0 | MIT OR Apache-2.0 | `THIRD_PARTY_LICENSES/rust-license-2a7df90e60fd5512.txt` | https://github.com/qnighy/yasna.rs |
| yoke | 0.8.3 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| yoke-derive | 0.8.2 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| zerocopy | 0.8.55 | BSD-2-Clause OR Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-24fa231567ace7e0.txt` | https://github.com/google/zerocopy |
| zerocopy-derive | 0.8.55 | BSD-2-Clause OR Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-24fa231567ace7e0.txt` | https://github.com/google/zerocopy |
| zerofrom | 0.1.8 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| zerofrom-derive | 0.1.7 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| zeroize | 1.9.0 | Apache-2.0 OR MIT | `THIRD_PARTY_LICENSES/rust-license-8c7516d4b27b1e49.txt` | https://github.com/RustCrypto/utils |
| zerotrie | 0.2.4 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| zerovec | 0.11.6 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| zerovec-derive | 0.11.3 | Unicode-3.0 | `THIRD_PARTY_LICENSES/rust-license-f367c1b8e1aa2624.txt` | https://github.com/unicode-org/icu4x |
| zmij | 1.0.23 | MIT | `THIRD_PARTY_LICENSES/rust-license-23f18e03dc49df91.txt` | https://github.com/dtolnay/zmij |
| zune-core | 0.5.1 | MIT OR Apache-2.0 OR Zlib | `THIRD_PARTY_LICENSES/rust-license-d30047bca3b51663.txt` | https://github.com/etemesi254/zune-image |
| zune-jpeg | 0.5.15 | MIT OR Apache-2.0 OR Zlib | `THIRD_PARTY_LICENSES/rust-license-d30047bca3b51663.txt` | https://github.com/etemesi254/zune-image/tree/dev/crates/zune-jpeg |

## Swift dependencies

| Package | Version | Revision | License | License text | Source |
|---|---|---|---|---|---|
| Sparkle | 2.9.6 | `ac2def288cbff5cfc7df3ffef6abdf45b72bcb0a` | MIT and bundled third-party notices | `THIRD_PARTY_LICENSES/swift-sparkle-license.txt` | https://github.com/sparkle-project/Sparkle.git |
| Yams | 6.2.2 | `a27b21e0c81c5bf42049b897a62aaf387e80f279` | MIT | `THIRD_PARTY_LICENSES/swift-yams-license.txt` | https://github.com/jpsim/Yams.git |
| ZIPFoundation | 0.9.20 | `22787ffb59de99e5dc1fbfe80b19c97a904ad48d` | MIT | `THIRD_PARTY_LICENSES/swift-zipfoundation-license.txt` | https://github.com/weichsel/ZIPFoundation.git |

## Bundled third-party assets

| Asset | Source revision | Copyright | License | License text | Bundled file | Source |
|---|---|---|---|---|---|---|
| Audio implementation attribution notice | `555dcc1d484737c4235cd221278244be89876131` | Upstream authors are identified in the bundled attribution notice. | Apache-2.0 | `THIRD_PARTY_LICENSES/audio-attributions.txt` | `ironmlx-audio/NOTICE.md` | https://github.com/apepkuss/ironmlx |
| DeepSeek Harness dark logo | `a9840f055f0091a3b729191a82fed28025ded3e1` | Copyright (c) 2026 DeepSeek | MIT | `THIRD_PARTY_LICENSES/asset-deepseek-harness-dark-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/deepseek-harness-logo-dark.svg` | https://github.com/deepseek-ai/deepseek-harness/blob/a9840f055f0091a3b729191a82fed28025ded3e1/apps/web/public/favicon-dark.svg |
| DeepSeek Harness light logo | `a9840f055f0091a3b729191a82fed28025ded3e1` | Copyright (c) 2026 DeepSeek | MIT | `THIRD_PARTY_LICENSES/asset-deepseek-harness-light-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/deepseek-harness-logo.svg` | https://github.com/deepseek-ai/deepseek-harness/blob/a9840f055f0091a3b729191a82fed28025ded3e1/apps/web/public/favicon.svg |
| DOMPurify | `3.1.6` | Copyright 2024 Dr.-Ing. Mario Heiderich, Cure53 and other contributors | Apache-2.0 OR MPL-2.0 | `THIRD_PARTY_LICENSES/asset-dompurify-apache-2.0-or-mpl-2.0.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/purify.min.js` | https://registry.npmjs.org/dompurify/-/dompurify-3.1.6.tgz |
| DSH Desktop community logo | `a170609b2c6426222cd9275d047f9409dcc753b0` | Copyright (c) 2026 DataElement | MIT | `THIRD_PARTY_LICENSES/asset-dsh-desktop-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/dsh-desktop-logo.png` | https://github.com/dataelement/dsh-desktop/blob/a170609b2c6426222cd9275d047f9409dcc753b0/build/app-icon.png |
| EmbeddingGemma 2 and Gemma4 implementation MIT notice | `3d87e88402f307efbf68e568971aa887ee7d9ed0` | Copyright © 2025 Prince Canuma | MIT | `THIRD_PARTY_LICENSES/lm-mlx-vlm-MIT.txt` | `ironmlx-lm/licenses/mlx-vlm-MIT.txt` | https://github.com/Blaizzy/mlx-vlm/blob/3d87e88402f307efbf68e568971aa887ee7d9ed0/LICENSE |
| Hermes Agent logo | `1706502aa70485440a64127475f780c193784d6d` | Copyright (c) 2025 Nous Research | MIT | `THIRD_PARTY_LICENSES/asset-hermes-agent-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/hermes-agent-logo.svg` | https://github.com/NousResearch/hermes-agent/blob/1706502aa70485440a64127475f780c193784d6d/website/static/img/apple-touch-icon.png |
| highlight.js | `11.10.0` | Copyright (c) 2006, Ivan Sagalaev; Copyright (c) 2006-2024 Josh Goebel and other contributors | BSD-3-Clause | `THIRD_PARTY_LICENSES/asset-highlightjs-bsd-3-clause.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/highlight.min.js` | https://registry.npmjs.org/@highlightjs/cdn-assets/-/cdn-assets-11.10.0.tgz |
| highlight.js Xcode style | `11.10.0` | Copyright (c) 2006, Ivan Sagalaev; Copyright (c) 2006-2024 Josh Goebel and other contributors | BSD-3-Clause | `THIRD_PARTY_LICENSES/asset-highlightjs-xcode-style-bsd-3-clause.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/highlight.css` | https://registry.npmjs.org/@highlightjs/cdn-assets/-/cdn-assets-11.10.0.tgz |
| HuggingFace inline logo (LobeHub) | `a94750e3f5f8fc33757b839d85030e742284e43a` | Copyright (c) 2023 LobeHub; brand marks belong to their respective owners. | MIT | `THIRD_PARTY_LICENSES/asset-huggingface-lobehub-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/dashboard2.html` | https://github.com/lobehub/lobe-icons/blob/a94750e3f5f8fc33757b839d85030e742284e43a/src/HuggingFace/components/Color.tsx |
| IndexTTS implementation MIT notice | `a7666367b8551656a2029ad75f259cb5e4936b3b` | Copyright (c) 2026 Didi | MIT | `THIRD_PARTY_LICENSES/audio-mlx-indextts2-MIT.txt` | `ironmlx-audio/licenses/mlx-indextts2-MIT.txt` | https://github.com/vanch007/mlx-indextts2 |
| Inkling 2 implementation MIT notice | `0c4c99192230f1943dd468d297f0b8a64ae7b7c2` | Copyright © 2023 Apple Inc.; Inkling implementation Copyright © 2026 Apple Inc. | MIT | `THIRD_PARTY_LICENSES/lm-mlx-lm-MIT.txt` | `ironmlx-lm/licenses/mlx-lm-MIT.txt` | https://github.com/ml-explore/mlx-lm/blob/0c4c99192230f1943dd468d297f0b8a64ae7b7c2/LICENSE |
| KaTeX | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/katex.min.js` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_AMS-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_AMS-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Caligraphic-Bold | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Caligraphic-Bold.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Caligraphic-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Caligraphic-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Fraktur-Bold | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Fraktur-Bold.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Fraktur-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Fraktur-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Main-Bold | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Main-Bold.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Main-BoldItalic | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Main-BoldItalic.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Main-Italic | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Main-Italic.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Main-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Main-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Math-BoldItalic | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Math-BoldItalic.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Math-Italic | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Math-Italic.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_SansSerif-Bold | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_SansSerif-Bold.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_SansSerif-Italic | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_SansSerif-Italic.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_SansSerif-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_SansSerif-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Script-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Script-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Size1-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Size1-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Size2-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Size2-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Size3-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Size3-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Size4-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Size4-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX font KaTeX_Typewriter-Regular | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/fonts/KaTeX_Typewriter-Regular.woff2` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| KaTeX stylesheet | `0.16.11` | Copyright (c) 2013-2020 Khan Academy and other contributors | MIT | `THIRD_PARTY_LICENSES/asset-katex-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/katex.min.css` | https://registry.npmjs.org/katex/-/katex-0.16.11.tgz |
| librosa algorithm ISC notice | `0.11.0` | Copyright (c) 2013-2023 librosa development team | ISC | `THIRD_PARTY_LICENSES/audio-librosa-ISC.txt` | `ironmlx-audio/licenses/librosa-ISC.txt` | https://github.com/librosa/librosa |
| marked Markdown parser | `12.0.2` | Copyright (c) 2018+, MarkedJS; Copyright (c) 2011-2018, Christopher Jeffrey; Copyright (c) 2004, John Gruber | MIT | `THIRD_PARTY_LICENSES/asset-marked-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/chat/vendor/marked.min.js` | https://registry.npmjs.org/marked/-/marked-12.0.2.tgz |
| MeCab native BSD notice | `0.1.0 (mecab-sys)` | Copyright (c) 2001-2008 Taku Kudo; Copyright (c) 2004-2008 Nippon Telegraph and Telephone Corporation | BSD-3-Clause | `THIRD_PARTY_LICENSES/audio-MeCab-BSD.txt` | `ironmlx-audio/licenses/MeCab-BSD.txt` | https://github.com/taku910/mecab |
| MLX Audio implementation MIT notice | `b1db0f21c1767b40b3496927f12df67495f0088b` | Copyright (c) 2024 Prince Canuma | MIT | `THIRD_PARTY_LICENSES/audio-mlx-audio-mit.txt` | `ironmlx-audio/licenses/mlx-audio-MIT.txt` | https://github.com/Blaizzy/mlx-audio |
| ModelScope inline logo (LobeHub) | `a94750e3f5f8fc33757b839d85030e742284e43a` | Copyright (c) 2023 LobeHub; brand marks belong to their respective owners. | MIT | `THIRD_PARTY_LICENSES/asset-modelscope-lobehub-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/dashboard2.html` | https://github.com/lobehub/lobe-icons/blob/a94750e3f5f8fc33757b839d85030e742284e43a/src/ModelScope/components/Color.tsx |
| oh-my-pi logo | `v17.2.12` | Copyright (c) 2025 Mario Zechner; Copyright (c) 2025-2026 Can Bölük | MIT | `THIRD_PARTY_LICENSES/asset-oh-my-pi-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/oh-my-pi-logo.svg` | https://github.com/can1357/oh-my-pi/blob/45e12e5bb758198a920c6070e7e64cb33b21beac/assets/icon.svg |
| OpenCode logo | `v2.2.5` | Copyright (c) 2025 opencode | MIT | `THIRD_PARTY_LICENSES/asset-opencode-mit.txt` | `ironmlx-app/Sources/IronMLXAppCore/Resources/opencode-logo.svg` | https://github.com/anomalyco/opencode/blob/9bbb8ce18c80f099e0e448775f59d965ead40a21/packages/ui/src/assets/favicon/favicon.svg |
| torchaudio algorithm BSD notice | `v2.10.0` | Copyright (c) 2017 Facebook Inc. (Soumith Chintala) | BSD-2-Clause | `THIRD_PARTY_LICENSES/audio-torchaudio-BSD.txt` | `ironmlx-audio/licenses/torchaudio-BSD.txt` | https://github.com/pytorch/audio |

OpenCode, Hermes Agent, oh-my-pi, Hugging Face and ModelScope names and logos identify
supported third-party integrations. No affiliation or endorsement is
implied. All trademarks remain the property of their respective owners.

## MPL source availability

- `option-ext 0.2.0`: source is available under MPL-2.0 at
  https://static.crates.io/crates/option-ext/option-ext-0.2.0.crate
  (a gzip-compressed tar source archive; version is locked in Cargo.lock).
  IronMLX's Apache-2.0 license does not restrict your rights to this source under MPL-2.0.
- `symphonia 0.5.5`: source is available under MPL-2.0 at
  https://static.crates.io/crates/symphonia/symphonia-0.5.5.crate
  (a gzip-compressed tar source archive; version is locked in Cargo.lock).
  IronMLX's Apache-2.0 license does not restrict your rights to this source under MPL-2.0.
- `symphonia-bundle-flac 0.5.5`: source is available under MPL-2.0 at
  https://static.crates.io/crates/symphonia-bundle-flac/symphonia-bundle-flac-0.5.5.crate
  (a gzip-compressed tar source archive; version is locked in Cargo.lock).
  IronMLX's Apache-2.0 license does not restrict your rights to this source under MPL-2.0.
- `symphonia-bundle-mp3 0.5.5`: source is available under MPL-2.0 at
  https://static.crates.io/crates/symphonia-bundle-mp3/symphonia-bundle-mp3-0.5.5.crate
  (a gzip-compressed tar source archive; version is locked in Cargo.lock).
  IronMLX's Apache-2.0 license does not restrict your rights to this source under MPL-2.0.
- `symphonia-core 0.5.5`: source is available under MPL-2.0 at
  https://static.crates.io/crates/symphonia-core/symphonia-core-0.5.5.crate
  (a gzip-compressed tar source archive; version is locked in Cargo.lock).
  IronMLX's Apache-2.0 license does not restrict your rights to this source under MPL-2.0.
- `symphonia-metadata 0.5.5`: source is available under MPL-2.0 at
  https://static.crates.io/crates/symphonia-metadata/symphonia-metadata-0.5.5.crate
  (a gzip-compressed tar source archive; version is locked in Cargo.lock).
  IronMLX's Apache-2.0 license does not restrict your rights to this source under MPL-2.0.
- `symphonia-utils-xiph 0.5.5`: source is available under MPL-2.0 at
  https://static.crates.io/crates/symphonia-utils-xiph/symphonia-utils-xiph-0.5.5.crate
  (a gzip-compressed tar source archive; version is locked in Cargo.lock).
  IronMLX's Apache-2.0 license does not restrict your rights to this source under MPL-2.0.

## Explicit exclusions

Apple system frameworks are supplied by macOS and are not copied into the
App Bundle. Model weights are downloaded separately by the user and are
outside this App-binary inventory; each model remains subject to its own
license and usage terms.

## Review boundary

The generated materials preserve source license texts and detect dependency
drift. Final license interpretation, attribution review, model-license policy,
CycloneDX SBOM approval, and authorization for public distribution remain
release legal and distribution gates.
