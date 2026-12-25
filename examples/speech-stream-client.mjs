// Speak text from stdin while it is still being written, over the ElevenLabs
// text-to-speech WebSocket. Writes raw mono s16le PCM to stdout. Node 22+.
// Set IRONMLX_API_KEY for a server that asks for a key.
import { parseArgs } from "node:util";

const { values: options } = parseArgs({
  options: {
    url: { type: "string", default: "ws://127.0.0.1:9068" },
    model: { type: "string", default: "mlx-community/Breeze-TTS-2-mlx" },
    format: { type: "string", default: "pcm_24000" },
    voice: { type: "string" },
    instructions: { type: "string" },
  },
});
if (!options.voice || process.stdout.isTTY) {
  console.error("Pass --voice PROFILE_ID, and pipe the PCM to a player or a file.");
  process.exit(2);
}
const fail = (message) => {
  console.error(message);
  process.exit(1);
};

const query = new URLSearchParams({ model_id: options.model, output_format: options.format });
const path = `/v1/text-to-speech/${encodeURIComponent(options.voice)}/stream-input`;
const key = process.env.IRONMLX_API_KEY;
const socket = new WebSocket(`${options.url}${path}?${query}`, {
  headers: key ? { "xi-api-key": key } : {},
});
const send = (message) => {
  if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
};

let complete = false;
socket.onopen = async () => {
  const { instructions } = options;
  send({ text: " ", ...(instructions && { ironmlx: { instructions } }) });
  process.stdin.setEncoding("utf8");
  for await (const text of process.stdin) send({ text });
  send({ text: "" });
};
socket.onmessage = ({ data }) => {
  const event = JSON.parse(data);
  if (event.error) fail(`Speech failed: ${event.message}`);
  if (event.audio) process.stdout.write(Buffer.from(event.audio, "base64"));
  complete ||= event.isFinal === true;
};
socket.onerror = () => fail("Cannot connect, or the connection was lost.");
socket.onclose = () => {
  if (!complete) fail("The connection closed before the speech was complete.");
  process.stdin.destroy();
};
