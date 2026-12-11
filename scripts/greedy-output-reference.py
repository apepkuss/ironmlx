#!/usr/bin/env python3
"""Record or check the greedy HTTP output of one serving configuration.

A reference file holds the model snapshot, the server arguments and every
request's output. `--record` starts the server with the given arguments and
writes a new file; it never replaces one. Without `--record` the script starts
the server with the arguments stored in the file and fails on the first output
that differs, so two builds can be shown to serve identical tokens.

The model path is stored relative to `--models-root`, so the file is portable
between machines that share the model store layout. Each run uses a
fresh data root that is removed afterwards. `target/release` needs
`mlx.metallib` beside the binary.

Reference files are not kept in the repository: the outputs depend on the
chip and change with every accepted numeric change. Record one with the build
to compare against, then check the other build against it:

    scripts/greedy-output-reference.py /tmp/ref.json --record --binary <base build> --model <snapshot>
    scripts/greedy-output-reference.py /tmp/ref.json
"""

import argparse
import base64
import concurrent.futures
import datetime
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
IMAGES = REPO / "ironmlx-lm/tests/fixtures/embedding_gemma2/images"
TEXT_PROMPTS = [
    "请只回答：一加一等于几？",
    "Explain recursion in two sentences.",
    "Write a Python function that adds two numbers.",
    "请用一句话介绍你自己。",
]


def records(count, question="Which warehouse holds record 0137, and how many crates does it hold?"):
    """Numbered facts and a question; 250 records are about 6,300 tokens."""
    lines = [
        f"Record {i:04d}: warehouse {i % 17} holds {(i * 7919) % 1000} crates "
        f"of item {(i * 104729) % 9973}."
        for i in range(count)
    ]
    return "\n".join(lines) + "\n\n" + question


def image(name):
    data = base64.b64encode((IMAGES / name).read_bytes()).decode()
    return dict(type="image_url", image_url=dict(url="data:image/png;base64," + data))


def function(name, description, properties, required):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=description,
            parameters=dict(type="object", properties=properties, required=required),
        ),
    )


WEATHER = function(
    "get_weather",
    "Get the current weather for a city.",
    dict(city=dict(type="string"), unit=dict(type="string", enum=["celsius", "fahrenheit"])),
    ["city"],
)
READ_FILE = function("read_file", "Read a text file.", dict(path=dict(type="string")), ["path"])
TOOLS = [WEATHER, READ_FILE]


def user(content):
    return [dict(role="user", content=content)]


def case(name, content, max_tokens, **extra):
    messages = content if isinstance(content, list) and content and "role" in content[0] else user(content)
    return dict(name=name, messages=messages, max_tokens=max_tokens, extra=extra)


def tool_cases():
    weather_question = "What's the weather in Paris in celsius?"
    call = dict(
        id="call_0",
        type="function",
        function=dict(name="get_weather", arguments='{"city": "Paris", "unit": "celsius"}'),
    )
    person = dict(
        type="object",
        properties=dict(name=dict(type="string"), age=dict(type="integer")),
        required=["name", "age"],
        additionalProperties=False,
    )
    return [
        case("tools-auto", weather_question, 128, tools=TOOLS),
        case("tools-parallel", "Read the files a.txt and b.txt.", 128, tools=TOOLS, parallel_tool_calls=True),
        case("tools-required", "Hello!", 128, tools=TOOLS, tool_choice="required"),
        case(
            "tools-named",
            "Show me the project configuration.",
            128,
            tools=TOOLS,
            tool_choice=dict(type="function", function=dict(name="read_file")),
        ),
        case(
            "tools-result",
            [
                dict(role="user", content=weather_question),
                dict(role="assistant", content="", tool_calls=[call]),
                dict(role="tool", tool_call_id="call_0", content='{"temperature": 18, "condition": "cloudy"}'),
            ],
            64,
            tools=TOOLS,
        ),
        case(
            "json-schema",
            "Give me a fictional person.",
            64,
            response_format=dict(type="json_schema", json_schema=dict(name="person", schema=person, strict=True)),
        ),
    ]


def cases(groups):
    rows = []
    for group in groups:
        if group == "text":
            rows += [case(f"text-{i}", p, 48) for i, p in enumerate(TEXT_PROMPTS)]
        elif group == "long":
            rows.append(case("long", records(250), 32))
        elif group == "images":
            rows.append(
                case(
                    "image-one",
                    [image("red-circle.png"), dict(type="text", text="Describe the image briefly.")],
                    48,
                )
            )
            rows.append(
                case(
                    "image-two",
                    [
                        image("blue-square.png"),
                        image("green-triangle.png"),
                        dict(type="text", text="Compare the two pictures briefly."),
                    ],
                    48,
                )
            )
        elif group == "long40k":
            rows.append(case("long40k", records(1600), 32))
        elif group == "long70k":
            rows.append(case("long70k", records(2800), 32))
        elif group == "prefix":
            # Shared prefixes: the second and third requests can reuse the first.
            first = records(250, "Which warehouse holds record 0042?")
            rows.append(case("prefix-first", first, 32))
            rows.append(case("prefix-second", records(250, "Which warehouse holds record 0199?"), 32))
            rows.append(case("prefix-repeat", first, 32))
        elif group == "tools":
            rows += tool_cases()
        else:
            raise SystemExit(f"unknown case group {group}")
    return rows


class Server:
    def __init__(self, binary, models_root, model, args, env, port, log):
        self.data_root = Path(tempfile.mkdtemp(prefix="ironmlx-greedy-reference-"))
        self.url = f"http://127.0.0.1:{port}"
        command = [str(binary), "serve", "--model", str(model), "--port", str(port)]
        command += ["--data-root", str(self.data_root)]
        command += [
            arg.replace("{model}", str(model)).replace("{models}", str(models_root))
            for arg in args
        ]
        self.log = open(log, "w")
        self.process = subprocess.Popen(
            command, stdout=self.log, stderr=subprocess.STDOUT, env=os.environ | env
        )

    def wait_ready(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            if self.process.poll() is not None:
                raise SystemExit(f"server exited with {self.process.returncode}; see {self.log.name}")
            try:
                with urllib.request.urlopen(self.url + "/healthz", timeout=3) as response:
                    health = json.load(response)
                if health.get("status") == "healthy":
                    return health
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise SystemExit(f"server not ready after {timeout} s; see {self.log.name}")
            time.sleep(1)

    def close(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()
        shutil.rmtree(self.data_root, ignore_errors=True)


def complete(url, case, stream=False):
    payload = dict(
        model="reference",
        messages=case["messages"],
        temperature=0,
        max_tokens=case["max_tokens"],
        stream=stream,
        chat_template_kwargs=dict(enable_thinking=False),
        **case["extra"],
    )
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        if not stream:
            result = json.load(response)
            choice = result["choices"][0]
            output = dict(
                content=choice["message"].get("content"),
                reasoning=choice["message"].get("reasoning_content"),
                finish_reason=choice["finish_reason"],
                prompt_tokens=result["usage"]["prompt_tokens"],
                completion_tokens=result["usage"]["completion_tokens"],
            )
            calls = choice["message"].get("tool_calls")
            if calls:
                # Call ids are generated per response; only the call itself is output.
                output["tool_calls"] = [
                    dict(name=c["function"]["name"], arguments=c["function"]["arguments"])
                    for c in calls
                ]
            return output
        content, finish = [], None
        for raw in response:
            if not raw.startswith(b"data: {"):
                continue
            for choice in json.loads(raw[6:]).get("choices", []):
                content.append(choice.get("delta", {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
        return dict(content="".join(content), finish_reason=finish)


def run(url, rows, concurrency):
    outputs = {row["name"]: complete(url, row) for row in rows}
    # The same request streamed must carry the same text.
    plain = next((row for row in rows if row["name"] == "text-1"), None)
    if plain:
        outputs["stream-" + plain["name"]] = complete(url, plain, stream=True)
    if concurrency > 1:
        text = [row for row in rows if row["name"].startswith("text-")]
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            batch = list(executor.map(lambda row: complete(url, row), text))
        for row, output in zip(text, batch):
            outputs["batch-" + row["name"]] = output
    return outputs


def engaged_paths(url):
    """Which optional paths actually ran, so a check cannot pass with one off."""
    with urllib.request.urlopen(url + "/healthz", timeout=10) as response:
        health = json.load(response)
    paging = health.get("paging") or {}
    active = paging.get("active_state") or {}
    return dict(
        mtp=(health.get("mtp") or {}).get("windows", 0) > 0,
        dflash2=bool((health.get("dflash2") or {}).get("enabled")),
        prefix_hits=(health.get("prefix_persistence") or {}).get("ssd_hits", 0) > 0,
        active_pages=active.get("read_pages", 0) + active.get("write_pages", 0) > 0,
        experts=paging.get("mode"),
        profile=paging.get("execution_profile"),
    )


def machine():
    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.strip()
    memory = int(
        subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
    )
    return dict(chip=chip, memory_gib=memory >> 30, macos=platform.mac_ver()[0])


def git_head():
    return subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--model", help="snapshot path relative to --models-root (record only)")
    parser.add_argument(
        "--server-arg",
        action="append",
        default=[],
        help="extra `ironmlx serve` argument (record only); `{model}` is the snapshot "
        "path and `{models}` the models root",
    )
    parser.add_argument(
        "--server-env",
        action="append",
        default=[],
        help="KEY=VALUE environment for the server (record only)",
    )
    parser.add_argument(
        "--cases",
        default="text,long",
        help="comma-separated request groups: text, long, images, long40k, long70k, "
        "prefix, tools (record only)",
    )
    parser.add_argument("--concurrency", type=int, default=1, help="concurrent text requests (record only)")
    parser.add_argument("--models-root", type=Path, default=Path.home() / ".ironmlx/models")
    parser.add_argument("--binary", type=Path, default=REPO / "target/release/ironmlx")
    parser.add_argument("--port", type=int, default=19190)
    parser.add_argument("--ready-timeout", type=int, default=900)
    parser.add_argument("--log", type=Path, help="server log (default: beside a temporary data root)")
    args = parser.parse_args()

    if args.record:
        if args.reference.exists():
            raise SystemExit(f"{args.reference} exists; record never replaces a reference")
        if not args.model:
            raise SystemExit("--record needs --model")
        setup = dict(
            model=args.model,
            server_args=args.server_arg,
            server_env=dict(item.split("=", 1) for item in args.server_env),
            cases=args.cases.split(","),
            concurrency=args.concurrency,
        )
    else:
        reference = json.loads(args.reference.read_text())
        setup = reference["setup"]
        # Older references name their groups through `images`.
        setup.setdefault("cases", ["text", "long"] + (["images"] if setup.get("images") else []))

    model = args.models_root / setup["model"]
    if not (model / "config.json").is_file():
        raise SystemExit(f"model snapshot not found: {model}")
    log = args.log or Path(tempfile.gettempdir()) / f"ironmlx-greedy-reference-{os.getpid()}.log"
    server = Server(
        args.binary,
        args.models_root,
        model,
        setup["server_args"],
        setup.get("server_env", {}),
        args.port,
        log,
    )
    try:
        started = time.monotonic()
        server.wait_ready(args.ready_timeout)
        load_seconds = time.monotonic() - started
        rows = cases(setup["cases"])
        started = time.monotonic()
        outputs = run(server.url, rows, setup["concurrency"])
        engaged = engaged_paths(server.url)
        request_seconds = time.monotonic() - started
    finally:
        server.close()

    for streamed in [k for k in outputs if k.startswith("stream-")]:
        if outputs[streamed]["content"] != outputs[streamed.removeprefix("stream-")]["content"]:
            raise SystemExit(f"{streamed} differs from its non-streamed output")

    timing = f"load {load_seconds:.0f} s, requests {request_seconds:.0f} s"
    if args.record:
        args.reference.parent.mkdir(parents=True, exist_ok=True)
        args.reference.write_text(
            json.dumps(
                dict(
                    setup=setup,
                    engaged=engaged,
                    recorded=dict(
                        date=datetime.date.today().isoformat(),
                        commit=git_head(),
                        machine=machine(),
                    ),
                    outputs=outputs,
                ),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        print(f"recorded {len(outputs)} outputs to {args.reference} ({timing})")
        os.remove(log)
        return

    # Older references record only which speculative decoder ran.
    want = reference.get("engaged") or reference["speculation"]
    got = {key: engaged.get(key) for key in want}
    if got != want:
        raise SystemExit(f"engaged paths {got} differ from {want}")
    expected = reference["outputs"]
    differences = [name for name in expected if outputs.get(name) != expected[name]]
    differences += [name for name in outputs if name not in expected]
    for name in differences:
        print(f"DIFF {name}\n  expected: {expected.get(name)}\n  actual:   {outputs.get(name)}")
    if differences:
        raise SystemExit(f"{len(differences)} of {len(expected)} outputs differ ({timing}); log {log}")
    print(f"all {len(expected)} outputs match {args.reference} ({timing})")
    os.remove(log)


if __name__ == "__main__":
    sys.exit(main())
