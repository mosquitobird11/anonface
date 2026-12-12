# AnonFace (web)

Turn a selfie into a tilt-to-look 3D portrait of someone who isn't you. Open it on a phone:
**https://mosquitobird11.github.io/anonface/**

Everything runs in the browser (ONNX Runtime Web, WebGPU with a WebAssembly fallback). Photos never leave the
device. The first visit downloads ~175 MB of models (~200 MB with model B), which are cached for next time.

Pipeline: YuNet finds the eyes → head-and-shoulders crop → MODNet cuts the person out → 3 rounds of
(random neighbour pixel swaps → face restorer → crop to the original outline) → ZipDepth depth → WebGL parallax
shader driven by the phone's tilt sensor.

Face restorer: **Model A** = RestoreFormer++, **Model B** = GFPGAN 1.4, **Model C** = GFPGAN once on the clean face
crop, then model A's passes starting from that, **Model D** = GFPGAN twice, then one RestoreFormer++ pass with
gentler swaps (50% of pixels instead of 60%), **Model F** = model D with 95% swaps (toggle on the start screen or
in the viewer).

`?ep=wasm` forces the CPU path. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for model licenses.

After editing the page's HTML/CSS/JS/shaders, run `python stamp.py` so browsers fetch the new files instead of
cached ones.
