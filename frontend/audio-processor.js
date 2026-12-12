// AudioWorklet that runs on the browser's real-time audio thread.
// Converts microphone audio to mono 16 kHz int16 PCM and posts fixed-size
// chunks (512 samples = 32 ms, the exact frame size Silero VAD expects).
//
// If the AudioContext already runs at 16 kHz (Chrome/Edge/Safari honour the
// requested rate and resample internally with a proper filter), samples pass
// straight through. Otherwise (e.g. Firefox at 48 kHz) we downsample with a
// box (averaging) filter, which doubles as a simple anti-aliasing low-pass.

class PCMCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetRate = opts.targetRate || 16000;
    this.chunkSamples = opts.chunkSamples || 512;
    this.ratio = sampleRate / this.targetRate; // `sampleRate` is a worklet global
    this.buf = new Int16Array(this.chunkSamples);
    this.len = 0;
    this.phase = 0;
    this.acc = 0;
    this.accN = 0;
  }

  emit(v) {
    const s = v < -1 ? -1 : v > 1 ? 1 : v;
    this.buf[this.len++] = s < 0 ? s * 0x8000 : s * 0x7fff;
    if (this.len === this.chunkSamples) {
      this.port.postMessage(this.buf.buffer, [this.buf.buffer]); // zero-copy transfer
      this.buf = new Int16Array(this.chunkSamples);
      this.len = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channels = input.length;
    const n = input[0].length;

    for (let i = 0; i < n; i++) {
      let v = input[0][i];
      if (channels > 1) {
        for (let c = 1; c < channels; c++) v += input[c][i];
        v /= channels;
      }
      if (this.ratio === 1) {
        this.emit(v);
        continue;
      }
      this.acc += v;
      this.accN++;
      this.phase += 1;
      if (this.phase >= this.ratio) {
        this.phase -= this.ratio;
        this.emit(this.acc / this.accN);
        this.acc = 0;
        this.accN = 0;
      }
    }
    return true; // keep processor alive
  }
}

registerProcessor("pcm-capture", PCMCaptureProcessor);
