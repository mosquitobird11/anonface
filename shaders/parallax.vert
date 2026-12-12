// Full-screen quad.  vUv is the portrait's texture coordinate (outside 0..1 = backdrop).  GLSL ES 1.00.
attribute vec2 aPos;      // -1..1
uniform vec2 uScale;      // fraction of the viewport the portrait spans in x and y
varying vec2 vUv;

void main() {
    vUv = vec2(0.5 + aPos.x * 0.5 / uScale.x, 0.5 - aPos.y * 0.5 / uScale.y);   // texture rows top-down
    gl_Position = vec4(aPos, 0.0, 1.0);
}
