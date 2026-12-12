# AnonFace (web)

Turn a selfie into a tilt-to-look 3D portrait of someone who isn't you. Open it on a phone:
**https://mosquitobird11.github.io/anonface/**

Everything runs in the browser (ONNX Runtime Web, WebGPU with a WebAssembly fallback). Photos never leave the
device. The first visit downloads ~175 MB of models, which are cached for next time.

Pipeline: YuNet finds the eyes → head-and-shoulders crop → MODNet cuts the person out → 3 rounds of
(random neighbour pixel swaps → RestoreFormer++ → crop to the original outline) → ZipDepth depth → WebGL parallax
shader driven by the phone's tilt sensor.

`?ep=wasm` forces the CPU path. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for model licenses.
