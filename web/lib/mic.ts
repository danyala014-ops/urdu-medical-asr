"use client";

export const SAMPLE_RATE = 16000;
const MIC_KEY = "urdu-asr:microphone";

export function savedMicId() {
  try {
    return localStorage.getItem(MIC_KEY) ?? "";
  } catch {
    return "";
  }
}

export function saveMicId(id: string) {
  try {
    localStorage.setItem(MIC_KEY, id);
  } catch {}
}

export async function listMics() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices
    .filter((d) => d.kind === "audioinput")
    .map((d, i) => ({ id: d.deviceId, label: d.label || `Microphone ${i + 1}` }));
}

export type Mic = { stop: () => Promise<void>; label: string };

/**
 * Opens the microphone and calls onAudio with 16 kHz mono float32 chunks of ~chunkSeconds.
 * The browser resamples when it can (AudioContext at 16 kHz); otherwise the audio is
 * low-pass averaged and resampled here.
 */
export async function openMic(opts: {
  deviceId?: string;
  chunkSeconds?: number;
  onAudio: (chunk: Float32Array) => void;
  onLevel?: (rms: number) => void;
}): Promise<Mic> {
  // Create and start the audio engine *before* waiting for the microphone permission prompt:
  // browsers only let audio start right after a click, and answering the prompt can take longer
  // than that. Created later, the engine stays paused and no sound ever arrives.
  let ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
  ctx.resume().catch(() => {});

  const constraints = (deviceId?: string) => ({
    audio: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
  let stream: MediaStream;
  try {
    try {
      stream = await navigator.mediaDevices.getUserMedia(constraints(opts.deviceId));
    } catch (e) {
      // The chosen microphone was unplugged (its id is remembered from earlier): use the default one.
      const name = (e as Error).name;
      if (!opts.deviceId || (name !== "OverconstrainedError" && name !== "NotFoundError")) throw e;
      stream = await navigator.mediaDevices.getUserMedia(constraints());
    }
  } catch (e) {
    ctx.close().catch(() => {});
    throw e;
  }
  const track = stream.getAudioTracks()[0];

  let source: MediaStreamAudioSourceNode;
  try {
    source = ctx.createMediaStreamSource(stream);
  } catch {
    ctx.close().catch(() => {});
    ctx = new AudioContext(); // e.g. Firefox: can't connect a 48 kHz mic to a 16 kHz engine
    source = ctx.createMediaStreamSource(stream);
  }
  if (!(await started(ctx))) {
    stream.getTracks().forEach((t) => t.stop());
    ctx.close().catch(() => {});
    throw new Error("The browser did not start the audio. Please press the button once more.");
  }
  await ctx.audioWorklet.addModule("/mic-worklet.js");
  const node = new AudioWorkletNode(ctx, "mic-capture");
  const resample = makeResampler(ctx.sampleRate, SAMPLE_RATE);
  const chunkSamples = Math.round((opts.chunkSeconds ?? 0.5) * SAMPLE_RATE);
  let pending: Float32Array[] = [];
  let pendingLen = 0;

  node.port.onmessage = (e: MessageEvent<Float32Array>) => {
    const samples = resample(e.data);
    pending.push(samples);
    pendingLen += samples.length;
    if (pendingLen >= chunkSamples) {
      const chunk = concat(pending, pendingLen);
      pending = [];
      pendingLen = 0;
      if (opts.onLevel) {
        let sum = 0;
        for (let i = 0; i < chunk.length; i++) sum += chunk[i] * chunk[i];
        opts.onLevel(Math.sqrt(sum / chunk.length));
      }
      opts.onAudio(chunk);
    }
  };
  source.connect(node);
  // Keep the graph running without playing the microphone back through the speakers.
  const mute = ctx.createGain();
  mute.gain.value = 0;
  node.connect(mute).connect(ctx.destination);

  return {
    label: track.label || "Microphone",
    async stop() {
      if (pendingLen) opts.onAudio(concat(pending, pendingLen));
      pending = [];
      pendingLen = 0;
      node.port.onmessage = null;
      stream.getTracks().forEach((t) => t.stop());
      await ctx.close();
    },
  };
}

/** Resume the audio engine; false if the browser keeps it paused (resume() can hang then). */
async function started(ctx: AudioContext) {
  if (ctx.state === "running") return true;
  await Promise.race([ctx.resume().catch(() => {}), new Promise((r) => setTimeout(r, 1500))]);
  return (ctx.state as AudioContextState) === "running";
}

function concat(parts: Float32Array[], len: number) {
  const out = new Float32Array(len);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

/** Streaming resampler: box low-pass over one input period, then linear interpolation. */
function makeResampler(from: number, to: number) {
  if (from === to) return (x: Float32Array) => x;
  const step = from / to;
  const width = Math.max(1, Math.round(step));
  let history = new Float32Array(0);
  let pos = 0; // position of the next output sample, in input samples relative to `history`
  return (x: Float32Array) => {
    const buf = concat([history, x], history.length + x.length);
    // moving average (anti-aliasing) of the last `width` samples
    const smooth = new Float32Array(buf.length);
    let acc = 0;
    for (let i = 0; i < buf.length; i++) {
      acc += buf[i];
      if (i >= width) acc -= buf[i - width];
      smooth[i] = acc / Math.min(i + 1, width);
    }
    const out: number[] = [];
    while (pos + 1 < buf.length) {
      const i = Math.floor(pos);
      const f = pos - i;
      out.push(smooth[i] * (1 - f) + smooth[i + 1] * f);
      pos += step;
    }
    const keep = Math.max(width, buf.length - Math.floor(pos));
    const cut = buf.length - keep;
    history = buf.slice(cut);
    pos -= cut;
    return Float32Array.from(out);
  };
}
